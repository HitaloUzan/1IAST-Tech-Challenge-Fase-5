# Databricks notebook source
# MAGIC %md
# MAGIC # 04 · Monitoramento
# MAGIC
# MAGIC | Sinal | Como é medido | Ação |
# MAGIC |---|---|---|
# MAGIC | Drift das entradas | PSI de cada campo: referência = pares de treino (2022–2023) × lote atual da tabela `previsoes` | PSI ≥ 0,10 alerta; ≥ 0,25 crítico → revisar o campo com a equipe e considerar retreino |
# MAGIC | Drift das previsões | PSI da probabilidade: previsões no teste (2024) × lote atual; proporção por prioridade | mudança forte sem mudança nas entradas indica problema no pipeline |
# MAGIC | Completude | % de alunos com indicadores ausentes e % de requisições inválidas | > 15% ausentes → conferir a coleta do PEDE |
# MAGIC | Qualidade realizada | quando o PEDE do ano seguinte é publicado: PR-AUC, recall e Brier das previsões feitas | queda de PR-AUC > 0,10 frente ao gate → retreinar e passar de novo pelo quality gate |
# MAGIC | Saúde do endpoint | estado do endpoint e versão servida | endpoint fora do ar → usar a previsão em lote (tabela `previsoes`) |
# MAGIC
# MAGIC Os resultados ficam na tabela `monitoramento` (histórico por execução).

# COMMAND ----------

# MAGIC %pip install -q -r ../requirements.txt

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

import json
import os
import sys
import uuid
from datetime import datetime, timezone

import mlflow
import numpy as np
import pandas as pd
from databricks.sdk import WorkspaceClient

sys.path.insert(0, os.path.abspath("../src"))
from passos import monitoring, train  # noqa: E402
from passos.features import RAW_INPUT, RAW_NUMERIC, TARGET  # noqa: E402

for name, default in [("catalog", "workspace"), ("schema", "passos_magicos"), ("endpoint", "passos-risco-queda-pedra")]:
    dbutils.widgets.text(name, default)
CATALOG, SCHEMA, ENDPOINT = (dbutils.widgets.get(k) for k in ("catalog", "schema", "endpoint"))
MODEL_NAME = f"{CATALOG}.{SCHEMA}.passos_risco_queda_pedra"
RUN_ID, RUN_AT = str(uuid.uuid4()), datetime.now(timezone.utc)
mlflow.set_registry_uri("databricks-uc")

champion_info = mlflow.MlflowClient().get_model_version_by_alias(MODEL_NAME, "champion")
champion = mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}@champion")
calibrated = champion.unwrap_python_model()
print("champion:", champion_info.version)

# COMMAND ----------

pairs = spark.table(f"{CATALOG}.{SCHEMA}.gold_treino").toPandas()
dev, test = train.split(pairs)
prev = spark.table(f"{CATALOG}.{SCHEMA}.previsoes").toPandas()
current = prev[prev["executado_em"] == prev["executado_em"].max()]
print(f"referencia: {len(dev)} pares | lote atual: {len(current)} alunos (ano {int(current['ano'].iloc[0])})")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Drift das entradas e das previsões

# COMMAND ----------

drift = monitoring.drift_report(dev, current, RAW_NUMERIC)

ref_prob = calibrated.calibrated.predict_interval(test[RAW_INPUT])[0]
pred_psi = monitoring.psi(pd.Series(ref_prob), current["prob_queda"])
prio_ref = pd.Series(np.where(ref_prob >= calibrated.thresholds["alta"], "alta",
                              np.where(ref_prob >= calibrated.thresholds["media"], "media", "baixa"))).value_counts(normalize=True)
prio_cur = current["prioridade"].value_counts(normalize=True)
pred_rows = [{"metrica": "psi_prob_queda", "grupo": "drift_previsao", "valor": pred_psi,
              "limite": f"alerta >= {monitoring.PSI_ALERT}", "status": monitoring.psi_status(pred_psi)}]
pred_rows += [{"metrica": f"pct_prioridade_{p}", "grupo": "drift_previsao", "valor": float(prio_cur.get(p, 0)),
               "limite": f"referencia {prio_ref.get(p, 0):.2f}", "status": "ok" if abs(prio_cur.get(p, 0) - prio_ref.get(p, 0)) < 0.15 else "alerta"}
              for p in ("alta", "media", "baixa")]

ausentes = current["campos_ausentes"].map(lambda s: len(json.loads(s)) > 0).mean()
invalidos = (current["status"] != "ok").mean()
quality_rows = [
    {"metrica": "pct_alunos_com_campos_ausentes", "grupo": "completude", "valor": float(ausentes), "limite": "<= 0.15",
     "status": "ok" if ausentes <= 0.15 else "alerta"},
    {"metrica": "pct_linhas_invalidas", "grupo": "completude", "valor": float(invalidos), "limite": "<= 0.05",
     "status": "ok" if invalidos <= 0.05 else "alerta"},
]
display(drift.sort_values("valor", ascending=False))
display(pd.DataFrame(pred_rows + quality_rows))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Qualidade realizada
# MAGIC - **Backtest:** previsões do champion para os pares 2024→2025, cujo resultado já é conhecido (o mesmo conjunto do quality gate).
# MAGIC - **Produção:** as previsões do lote atual (ano previsto = 2026) só podem ser avaliadas quando o PEDE 2026 for publicado; até lá o status é "aguardando".

# COMMAND ----------

backtest = monitoring.realized_quality(ref_prob, test[TARGET].to_numpy(), calibrated.thresholds["media"],
                                       reference_pr_auc=float(champion_info.tags["teste_pr_auc"]))
backtest["metrica"] = "backtest_" + backtest["metrica"]

ano_previsto = int(current["ano_previsto"].iloc[0])
realizado = spark.table(f"{CATALOG}.{SCHEMA}.gold_features").where(f"ano = {ano_previsto}").select("ra", "pedra_rank").toPandas()
joined = current.merge(realizado.rename(columns={"pedra_rank": "pedra_rank_real"}), on="ra", how="inner")
if len(joined):
    y = (joined["pedra_rank_real"] < joined["pedra_rank"]).astype(int).to_numpy()
    producao = monitoring.realized_quality(joined["prob_queda"].to_numpy(), y, calibrated.thresholds["media"],
                                           float(champion_info.tags["teste_pr_auc"]))
else:
    producao = pd.DataFrame([{"metrica": "qualidade_producao", "grupo": "qualidade_realizada", "valor": np.nan,
                              "limite": f"PEDE {ano_previsto}", "status": "aguardando"}])
display(pd.concat([backtest, producao], ignore_index=True))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Endpoint e registro do monitoramento

# COMMAND ----------

w = WorkspaceClient()
try:
    ep = w.serving_endpoints.get(ENDPOINT)
    served = ep.config.served_entities[0]
    endpoint_ok = str(ep.state.ready).endswith("READY") and served.entity_version == champion_info.version
    endpoint_row = {"metrica": "endpoint_pronto_com_champion", "grupo": "operacao", "valor": float(endpoint_ok),
                    "limite": f"versao {champion_info.version}", "status": "ok" if endpoint_ok else "critico"}
except Exception as exc:
    endpoint_row = {"metrica": "endpoint_pronto_com_champion", "grupo": "operacao", "valor": 0.0,
                    "limite": str(exc)[:80], "status": "critico"}

report = pd.concat([drift[["metrica", "grupo", "valor", "limite", "status"]], pd.DataFrame(pred_rows + quality_rows),
                    backtest, producao, pd.DataFrame([endpoint_row])], ignore_index=True)
report["modelo_versao"] = str(champion_info.version)
report["run_id"] = RUN_ID
report["executado_em"] = RUN_AT
report["valor"] = report["valor"].astype(float)
spark.createDataFrame(report).write.mode("append").option("mergeSchema", "true").saveAsTable(f"{CATALOG}.{SCHEMA}.monitoramento")

criticos = report[report["status"] == "critico"]["metrica"].tolist()
alertas = report[report["status"] == "alerta"]["metrica"].tolist()
print("criticos:", criticos)
print("alertas:", alertas)
print("RECOMENDACAO:", "retreinar e passar pelo quality gate" if criticos else "manter o champion")

# COMMAND ----------

dbutils.notebook.exit(json.dumps({"criticos": criticos, "alertas": alertas}))

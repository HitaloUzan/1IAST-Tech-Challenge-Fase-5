# Databricks notebook source
# MAGIC %md
# MAGIC # 03 · Quality gate, registro, deploy e inferência
# MAGIC
# MAGIC 1. **Quality gate**: aplica os critérios de `config/quality_gate.yml` (fixados antes do treino) ao candidato, no teste fora do tempo (2024→2025).
# MAGIC 2. **Registro**: a versão vai para o Unity Catalog com descrição, tags de rastreabilidade e assinatura de entrada/saída. Só recebe o alias `@champion` se passar no gate; se reprovar, o pipeline para aqui.
# MAGIC 3. **Deploy**: endpoint REST de Model Serving (CPU, escala a zero) servindo a versão `@champion`.
# MAGIC 4. **Inferência**: chamadas com entrada válida e inválida, e previsão em lote dos alunos de 2025 (tabela `previsoes`, base do monitoramento).

# COMMAND ----------

# MAGIC %pip install -q -r ../requirements.txt

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

import json
import os
import sys
from datetime import datetime, timedelta, timezone

import mlflow
import pandas as pd
import yaml
from databricks.sdk import WorkspaceClient
from databricks.sdk.service.serving import EndpointCoreConfigInput, ServedEntityInput
from mlflow import MlflowClient
from sklearn.metrics import average_precision_score

sys.path.insert(0, os.path.abspath("../src"))
from passos import train  # noqa: E402
from passos.features import RAW_INPUT, RAW_NUMERIC, TARGET  # noqa: E402

for name, default in [("catalog", "workspace"), ("schema", "passos_magicos"), ("experiment", ""),
                      ("git_commit", "local"), ("endpoint", "passos-risco-queda-pedra")]:
    dbutils.widgets.text(name, default)
CATALOG, SCHEMA = dbutils.widgets.get("catalog"), dbutils.widgets.get("schema")
ENDPOINT = dbutils.widgets.get("endpoint")
GIT_COMMIT = dbutils.widgets.get("git_commit")
MODEL_NAME = f"{CATALOG}.{SCHEMA}.passos_risco_queda_pedra"
EXPERIMENT = dbutils.widgets.get("experiment") or f"/Users/{spark.sql('select current_user()').first()[0]}/passos_magicos_experimentos"

mlflow.set_registry_uri("databricks-uc")
mlflow.set_experiment(EXPERIMENT)
client = MlflowClient()
w = WorkspaceClient()

with open("../config/quality_gate.yml") as fh:
    GATE = yaml.safe_load(fh)

parent_id = dbutils.jobs.taskValues.get(taskKey="train_and_evaluate", key="parent_run_id", debugValue="")
if not parent_id:  # interactive run: take the latest training run
    parent_id = mlflow.search_runs(filter_string="tags.etapa = 'treino'", order_by=["start_time DESC"], max_results=1).iloc[0]["run_id"]
parent = client.get_run(parent_id)
CANDIDATE_RUN, BASELINE_RUN = parent.data.tags["candidato_run_id"], parent.data.tags["baseline_run_id"]
TABLE_VERSION = parent.data.tags["tabela_versao"]
print("treino:", parent_id, "| candidato:", parent.data.tags["candidato"], CANDIDATE_RUN)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1 · Quality gate

# COMMAND ----------

pairs = spark.read.option("versionAsOf", int(TABLE_VERSION)).table(f"{CATALOG}.{SCHEMA}.gold_treino").toPandas()
_, test = train.split(pairs)

def calibrated_from(run_id):
    return mlflow.pyfunc.load_model(f"runs:/{run_id}/model").unwrap_python_model()

cand, base = calibrated_from(CANDIDATE_RUN), calibrated_from(BASELINE_RUN)
cand_prob = cand.calibrated.predict_interval(test[RAW_INPUT])[0]
base_prob = base.calibrated.predict_interval(test[RAW_INPUT])[0]
cand_cv = client.get_run(CANDIDATE_RUN).data.metrics["cv_pr_auc_selecao"]

gate = train.evaluate_gate(cand_prob, cand.thresholds["media"], cand_cv, base_prob, test, GATE)
approved = bool(gate.loc[gate["bloqueante"], "passou"].all())
display(gate)

with mlflow.start_run(run_id=parent_id):
    with mlflow.start_run(run_name="quality-gate", nested=True):
        mlflow.set_tags({"etapa": "quality_gate", "candidato_run_id": CANDIDATE_RUN, "aprovado": str(approved)})
        mlflow.log_metrics({f"gate_{r.criterio}": float(r.valor) for r in gate.itertuples()})
        mlflow.log_table(gate, "quality_gate_resultado.json")
        mlflow.log_dict(GATE, "quality_gate_criterios.yml")
client.set_tag(CANDIDATE_RUN, "quality_gate", "aprovado" if approved else "reprovado")
print("APROVADO" if approved else "REPROVADO")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2 · Registro no Unity Catalog

# COMMAND ----------

# Idempotent: a rerun of this step reuses the version already registered for the same candidate run.
existing = [v for v in client.search_model_versions(f"name = '{MODEL_NAME}'") if v.run_id == CANDIDATE_RUN]
mv = (min(existing, key=lambda v: int(v.version)) if existing
      else mlflow.register_model(f"runs:/{CANDIDATE_RUN}/model", MODEL_NAME))
print("versao", mv.version, "(reutilizada)" if existing else "(nova)")
gate_txt = "; ".join(f"{r.criterio}={r.valor:.3f} ({'ok' if r.passou else 'falhou'})" for r in gate.itertuples())
client.update_registered_model(MODEL_NAME, description=(
    "Probabilidade de o aluno da Passos Mágicos cair de Pedra no ano seguinte (sinal de apoio pedagógico, "
    "não decisão). Entrada: indicadores do ano t. Saída: probabilidade calibrada (Cross Venn-Abers) com "
    "intervalo, prioridade, fatores e campos ausentes."))
client.update_model_version(MODEL_NAME, mv.version, description=f"Familia {parent.data.tags['candidato']}. Gate: {gate_txt}")
for key, value in {"quality_gate": "aprovado" if approved else "reprovado", "git_commit": GIT_COMMIT,
                   "treino_run_id": parent_id, "tabela_treino_versao": TABLE_VERSION,
                   "familia": parent.data.tags["candidato"],
                   "teste_pr_auc": f"{average_precision_score(test[TARGET], cand_prob):.4f}"}.items():
    client.set_model_version_tag(MODEL_NAME, mv.version, key, value)

if not approved:
    raise RuntimeError(f"Versao {mv.version} reprovada no quality gate: nao recebe @champion nem vai para o endpoint")
client.set_registered_model_alias(MODEL_NAME, "champion", mv.version)
info = client.get_model_version(MODEL_NAME, mv.version)
print(f"{MODEL_NAME} v{mv.version} -> @champion")
print("assinatura:", mlflow.models.get_model_info(f"models:/{MODEL_NAME}/{mv.version}").signature)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3 · Deploy no Model Serving

# COMMAND ----------

served = ServedEntityInput(entity_name=MODEL_NAME, entity_version=str(mv.version),
                           workload_size="Small", scale_to_zero_enabled=True)
existing = {e.name for e in w.serving_endpoints.list()}
if ENDPOINT in existing:
    w.serving_endpoints.update_config_and_wait(name=ENDPOINT, served_entities=[served], timeout=timedelta(minutes=45))
else:
    w.serving_endpoints.create_and_wait(name=ENDPOINT, config=EndpointCoreConfigInput(name=ENDPOINT, served_entities=[served]),
                                        timeout=timedelta(minutes=45))
state = w.serving_endpoints.get(ENDPOINT)
print(ENDPOINT, state.state.ready, [(e.entity_name, e.entity_version) for e in state.config.served_entities])

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4 · Inferência no endpoint: entrada válida e inválida

# COMMAND ----------

features_2025 = spark.table(f"{CATALOG}.{SCHEMA}.gold_features").where("ano = 2025 AND pedra_rank > 0 AND NOT casa_magica").toPandas()
sample = features_2025[RAW_INPUT].head(3)
valid_records = json.loads(sample.to_json(orient="records"))

def query(records):
    try:
        return pd.DataFrame(w.serving_endpoints.query(name=ENDPOINT, dataframe_records=records).predictions), None
    except Exception as exc:
        return None, str(exc)[:400]

ok_out, _ = query(valid_records)
display(pd.concat([sample.reset_index(drop=True), ok_out], axis=1))

invalid_cases = {
    "fora_da_faixa (ieg=12)": [{**valid_records[0], "ieg": 12}],
    "aluno_quartzo (inde=5.4)": [{**valid_records[0], "inde": 5.4}],
    "tipo_errado (ida='seis')": [{**valid_records[0], "ida": "seis"}],
    "sem_campo_obrigatorio (sem inde)": [{k: v for k, v in valid_records[0].items() if k != "inde"}],
}
rows = []
for case, records in invalid_cases.items():
    out, err = query(records)
    rows.append({"caso": case, "status": None if out is None else out.loc[0, "status"],
                 "resposta": err if out is None else out.loc[0, "erros"]})
invalid_report = pd.DataFrame(rows)
display(invalid_report)

with mlflow.start_run(run_id=parent_id):
    with mlflow.start_run(run_name="deploy-e-inferencia", nested=True):
        mlflow.set_tags({"etapa": "deploy", "endpoint": ENDPOINT, "modelo": MODEL_NAME, "versao": str(mv.version)})
        mlflow.log_table(pd.concat([sample.reset_index(drop=True), ok_out], axis=1), "inferencia_valida.json")
        mlflow.log_table(invalid_report, "inferencia_invalida.json")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5 · Previsão em lote: alunos de 2025 (risco para 2026)
# MAGIC A tabela `previsoes` guarda cada execução com a versão do modelo, as entradas e as saídas. É a base do monitoramento (drift das entradas, distribuição das previsões e, quando sair o PEDE 2026, a qualidade real).

# COMMAND ----------

champion = mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}@champion")
features_2025[RAW_NUMERIC] = features_2025[RAW_NUMERIC].astype("float64")  # signature expects doubles
scored = champion.predict(features_2025[RAW_INPUT])
batch = pd.concat([features_2025[["ra", "ano", *RAW_INPUT]].reset_index(drop=True), scored], axis=1)
batch["ano_previsto"] = batch["ano"] + 1
batch["modelo"] = MODEL_NAME
batch["modelo_versao"] = str(mv.version)
batch["executado_em"] = datetime.now(timezone.utc)
spark.createDataFrame(batch).write.mode("append").option("mergeSchema", "true").saveAsTable(f"{CATALOG}.{SCHEMA}.previsoes")
display(batch.groupby("prioridade", dropna=False).size().rename("alunos").reset_index())

# COMMAND ----------

dbutils.notebook.exit(json.dumps({"modelo": MODEL_NAME, "versao": mv.version, "endpoint": ENDPOINT, "gate": approved}))

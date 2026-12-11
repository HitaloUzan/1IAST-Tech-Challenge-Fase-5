# Databricks notebook source
# MAGIC %md
# MAGIC # 01 · Dados, qualidade e features
# MAGIC
# MAGIC **Objetivo:** levar a base PEDE (2022–2025) do Excel original até uma tabela de treino pronta, com cada etapa validada.
# MAGIC
# MAGIC | Camada | Tabela | Conteúdo |
# MAGIC |---|---|---|
# MAGIC | Bronze | `bronze_pede_<ano>` | Cópia fiel de cada aba, colunas renomeadas para o padrão Delta, valores como texto |
# MAGIC | Silver | `silver_alunos` | Uma linha por aluno-ano, esquema único entre os anos, tipos corrigidos |
# MAGIC | Gold | `gold_features` | Features do ano *t* para todos os alunos (base de inferência) |
# MAGIC | Gold | `gold_treino` | Pares (ano *t* → *t+1*) com o alvo `cai_pedra` |
# MAGIC | Qualidade | `dq_resultados` | Resultado de cada verificação, por execução |
# MAGIC
# MAGIC **Alvo:** `cai_pedra = 1` quando a Pedra do aluno no ano seguinte é inferior à do ano atual.

# COMMAND ----------

# MAGIC %pip install -q -r ../requirements.txt

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

import os
import sys
import uuid
from datetime import datetime, timezone

import pandas as pd

sys.path.insert(0, os.path.abspath("../src"))
from passos import data, features, quality  # noqa: E402

dbutils.widgets.text("catalog", "workspace")
dbutils.widgets.text("schema", "passos_magicos")
CATALOG = dbutils.widgets.get("catalog")
SCHEMA = dbutils.widgets.get("schema")
SOURCE = f"/Volumes/{CATALOG}/{SCHEMA}/raw/BASE_DE_DADOS_PEDE_DATATHON.xlsx"
RUN_ID = str(uuid.uuid4())
RUN_AT = datetime.now(timezone.utc)
spark.sql(f"USE {CATALOG}.{SCHEMA}")
print(SOURCE, RUN_ID)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Bronze: ingestão fiel das 4 abas

# COMMAND ----------

def to_bronze(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out.columns = [data.normalize_column(c) for c in out.columns]
    out = out.loc[:, ~pd.Index(out.columns).duplicated()]
    out = out.astype(object).where(out.notna(), None)
    out = out.apply(lambda s: s.map(lambda v: None if v is None else str(v)))
    out["_source_file"] = SOURCE
    out["_ingested_at"] = RUN_AT.isoformat()
    return out


raw_sheets = data.read_excel_sheets(SOURCE)
for year, df in raw_sheets.items():
    bronze = to_bronze(df)
    (spark.createDataFrame(bronze, schema=", ".join(f"`{c}` string" for c in bronze.columns))
        .write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(f"bronze_pede_{year}"))
    print(year, bronze.shape)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Silver: esquema único entre os anos
# MAGIC
# MAGIC Transformações aplicadas (todas em `src/passos/data.py`):
# MAGIC - **Fase**: 2024 e 2025 misturam fase e turma (`7E`); 2025 renumerou as fases. Tudo é levado à escala 2022–2024 (ALFA=0 … 9) pela tabela oficial de equivalência.
# MAGIC - **Idade 2023**: veio como data serial do Excel (`1900-01-08` = 8 anos) e é convertida.
# MAGIC - **INDE 2024**: valor `INCLUIR` vira nulo.
# MAGIC - **Pedra**: nomes padronizados (Ágata/Agata); quando ausente, é derivada do INDE pelas faixas observadas (Quartzo < 6, Ágata < 7, Ametista < 8, Topázio ≥ 8).
# MAGIC - **Indicadores**: limitados a 0–10 (há valores como 10,002 por arredondamento).
# MAGIC - **Gênero e instituição**: categorias unificadas entre os anos. O gênero fica na silver só para auditoria de viés; nunca entra no modelo.

# COMMAND ----------

bronze_frames = {year: spark.table(f"bronze_pede_{year}").drop("_source_file", "_ingested_at").toPandas() for year in data.YEARS}
silver = data.build_silver(bronze_frames)
spark.createDataFrame(silver).write.mode("overwrite").option("overwriteSchema", "true").saveAsTable("silver_alunos")
display(silver.groupby("ano").agg(alunos=("ra", "count"), inde_medio=("inde", "mean"), sem_inde=("inde", lambda s: s.isna().sum())).reset_index())

# COMMAND ----------

# MAGIC %md
# MAGIC ## Gold: features e alvo
# MAGIC
# MAGIC - **Unidade de análise:** aluno-ano. **Momento da previsão:** fim do ano *t*, depois do fechamento do INDE.
# MAGIC - **Entradas do modelo** (`gold_features`): só informação disponível no ano *t* (indicadores, notas, INDE e histórico). As features derivadas são calculadas dentro do próprio modelo (`FeatureBuilder`), para treino e produção usarem o mesmo código.
# MAGIC - **Vínculo entre anos:** em 2025 o RA foi reemitido (o mesmo código aponta para outro aluno). O aluno de 2025 é ligado ao de 2024 pelo INDE 24 registrado na própria aba, e a verificação `historico_inde_coerente_no_vinculo` bloqueia o pipeline se o vínculo não bater.
# MAGIC - **Excluídos do modelo:** RA, nome, turma, gênero, textos de avaliadores e qualquer dado do ano *t+1*.
# MAGIC - **Fora do alvo:** alunos Quartzo (não há Pedra abaixo) e alunos da Casa Mágica em 2025 (INDE com outra fórmula).

# COMMAND ----------

inputs = features.build_inputs(silver)
pairs = features.build_training_pairs(inputs)

spark.createDataFrame(inputs).write.mode("overwrite").option("overwriteSchema", "true").saveAsTable("gold_features")
spark.createDataFrame(pairs).write.mode("overwrite").option("overwriteSchema", "true").saveAsTable("gold_treino")

display(pairs.groupby("ano").agg(pares=(features.TARGET, "size"), taxa_queda=(features.TARGET, "mean")).reset_index())

# COMMAND ----------

# MAGIC %md
# MAGIC ## Qualidade
# MAGIC Checks bloqueantes interrompem o pipeline; os demais ficam registrados como alerta.
# MAGIC
# MAGIC | Tipo | Verificações |
# MAGIC |---|---|
# MAGIC | Tipos | valores não numéricos em campos numéricos (bronze; só `INCLUIR` é tolerado) e esquema numérico da silver |
# MAGIC | Nulos | % de nulos por indicador, INDE e idade, por ano |
# MAGIC | Duplicidade | RA único por ano; par aluno-ano único na gold |
# MAGIC | Faixas plausíveis | indicadores e INDE entre 0 e 10; idade entre 5 e 30; fase mapeada; Pedra válida |
# MAGIC | Consistência | IDA coerente com as notas; histórico do INDE coerente no vínculo entre anos |
# MAGIC | Alvo | taxa de queda entre 5% e 60% e pelo menos 300 pares por ano |

# COMMAND ----------

results = quality.check_types(bronze_frames) + quality.check_silver_schema(silver) + quality.check_silver(silver) + quality.check_linkage(silver) + quality.check_pairs(pairs, features.TARGET)
dq = quality.to_frame(results)
dq["run_id"] = RUN_ID
dq["executado_em"] = RUN_AT
dq["ano"] = dq["ano"].astype("Int64")
spark.createDataFrame(dq).write.mode("append").option("mergeSchema", "true").saveAsTable("dq_resultados")
display(dq[~dq["passou"]])

failures = quality.blocking_failures(results)
if failures:
    raise ValueError(f"{len(failures)} verificacoes bloqueantes falharam: {[f.check for f in failures]}")
print(f"{len(results)} verificacoes, {int((~dq['passou']).sum())} alertas, 0 bloqueantes")

# COMMAND ----------

dbutils.notebook.exit(f"ok: {len(pairs)} pares, {len(results)} verificacoes")

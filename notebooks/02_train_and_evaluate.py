# Databricks notebook source
# MAGIC %md
# MAGIC # 02 · Treino, comparação e rastreamento (MLflow)
# MAGIC
# MAGIC | Etapa | Como |
# MAGIC |---|---|
# MAGIC | Dados | `gold_treino` (versão Delta registrada no run) |
# MAGIC | Divisão | **desenvolvimento** = pares 2022→2023 e 2023→2024; **teste fora do tempo** = 2024→2025, nunca usado para ajustar nada |
# MAGIC | Validação | 5 folds estratificados **agrupados por aluno** (o mesmo aluno nunca está no treino e na validação do mesmo fold) |
# MAGIC | Modelos | baseline (regressão logística só com a distância até a Pedra de baixo), regressão logística, LightGBM e CatBoost; os três últimos ajustados com **Optuna** |
# MAGIC | Calibração | **Cross Venn-Abers**: probabilidade calibrada + intervalo de incerteza para cada aluno |
# MAGIC | Métrica principal | **PR-AUC**: classes desbalanceadas e o foco é encontrar quem vai cair |
# MAGIC | Seleção | regra em `config/quality_gate.yml` (revisão 2: **regra de 1 erro-padrão**, o modelo mais simples entre os empatados na validação cruzada). O teste não participa da escolha |

# COMMAND ----------

# MAGIC %pip install -q -r ../requirements.txt

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

import os
import sys
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
import yaml
from sklearn.calibration import calibration_curve
from sklearn.metrics import ConfusionMatrixDisplay, PrecisionRecallDisplay

sys.path.insert(0, os.path.abspath("../src"))
from passos import model as m, packaging, train  # noqa: E402
from passos.features import RAW_INPUT, TARGET  # noqa: E402

for name, default in [("catalog", "workspace"), ("schema", "passos_magicos"), ("experiment", ""),
                      ("git_commit", "local"), ("trials_scale", "1.0")]:
    dbutils.widgets.text(name, default)
CATALOG, SCHEMA = dbutils.widgets.get("catalog"), dbutils.widgets.get("schema")
EXPERIMENT = dbutils.widgets.get("experiment") or f"/Users/{spark.sql('select current_user()').first()[0]}/passos_magicos_experimentos"
GIT_COMMIT = dbutils.widgets.get("git_commit")
TRIALS_SCALE = float(dbutils.widgets.get("trials_scale"))
TABLE = f"{CATALOG}.{SCHEMA}.gold_treino"

with open("../config/quality_gate.yml") as fh:
    GATE = yaml.safe_load(fh)
MIN_RECALL = GATE["threshold"]["min_recall"]
mlflow.set_experiment(EXPERIMENT)
print(EXPERIMENT, GIT_COMMIT)

# COMMAND ----------

table_version = spark.sql(f"DESCRIBE HISTORY {TABLE} LIMIT 1").first()["version"]
pairs = spark.read.option("versionAsOf", table_version).table(TABLE).toPandas()
generos = spark.table(f"{CATALOG}.{SCHEMA}.silver_alunos").select("ra", "ano", "genero").toPandas()
dev, test = train.split(pairs)
print(f"versao {table_version}: dev={len(dev)} (queda {dev[TARGET].mean():.1%}), teste={len(test)} (queda {test[TARGET].mean():.1%})")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Treino de cada família
# MAGIC Cada família vira um run filho no MLflow, com parâmetros, métricas de validação cruzada e de teste, o histórico do Optuna (métrica `optuna_cv_pr_auc` por tentativa), gráficos e o modelo empacotado (pyfunc com assinatura).

# COMMAND ----------

def plots(res: train.FamilyResult, outdir: str) -> list[str]:
    y = test[TARGET].to_numpy()
    files = []
    fig, ax = plt.subplots(figsize=(5, 4))
    PrecisionRecallDisplay.from_predictions(y, res.test_prob, ax=ax, name=res.family)
    ax.axhline(y.mean(), ls="--", c="grey", label="sem habilidade")
    ax.set_title("Precision-recall (teste 2024→2025)"); ax.legend()
    files.append(os.path.join(outdir, "pr_curve_teste.png")); fig.savefig(files[-1], bbox_inches="tight"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 4))
    frac, mean_pred = calibration_curve(y, res.test_prob, n_bins=8, strategy="quantile")
    ax.plot(mean_pred, frac, "o-", label=res.family); ax.plot([0, 1], [0, 1], "--", c="grey")
    ax.set_xlabel("probabilidade prevista"); ax.set_ylabel("taxa real de queda"); ax.set_title("Calibração (teste)")
    files.append(os.path.join(outdir, "calibracao_teste.png")); fig.savefig(files[-1], bbox_inches="tight"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(4, 4))
    ConfusionMatrixDisplay.from_predictions(y, res.test_prob >= res.threshold, ax=ax, colorbar=False,
                                            display_labels=["não cai", "cai"])
    ax.set_title(f"Teste, limiar {res.threshold:.2f}")
    files.append(os.path.join(outdir, "matriz_confusao_teste.png")); fig.savefig(files[-1], bbox_inches="tight"); plt.close(fig)
    return files


def segments(res: train.FamilyResult) -> pd.DataFrame:
    frame = test.assign(y=test[TARGET], prob=res.test_prob, grupo_fase=m.fase_group(test["fase"]))
    frame = frame.merge(generos, on=["ra", "ano"], how="left")
    frame["genero"] = frame["genero"].fillna("nao_informado")
    return pd.concat([m.segment_metrics(frame, "grupo_fase", res.threshold),
                      m.segment_metrics(frame, "genero", res.threshold)], ignore_index=True)


results: dict[str, train.FamilyResult] = {}
run_ids: dict[str, str] = {}

with mlflow.start_run(run_name="treino-passos") as parent:
    mlflow.set_tags({"git_commit": GIT_COMMIT, "tabela": TABLE, "tabela_versao": str(table_version),
                     "etapa": "treino", "alvo": TARGET})
    mlflow.log_params({"n_dev": len(dev), "n_teste": len(test), "min_recall": MIN_RECALL,
                       "divisao": "dev=2022-2023 (cv agrupada por aluno), teste=2024->2025"})
    mlflow.log_dict(GATE, "quality_gate.yml")
    try:
        mlflow.log_input(mlflow.data.load_delta(table_name=TABLE, version=table_version), context="treino")
    except Exception as exc:  # lineage is a nice-to-have; never block training on it
        print("log_input:", exc)

    for family in train.FAMILIES:
        n_trials = int(round(train.DEFAULT_TRIALS[family] * TRIALS_SCALE))
        with mlflow.start_run(run_name=family, nested=True) as child:
            def on_trial(number, params, score):
                mlflow.log_metric("optuna_cv_pr_auc", score, step=number)

            res = train.run_family(family, dev, test, MIN_RECALL, n_trials, on_trial)
            results[family], run_ids[family] = res, child.info.run_id
            mlflow.set_tags({"familia": family, "git_commit": GIT_COMMIT, "tabela_versao": str(table_version)})
            mlflow.log_params({"familia": family, "optuna_trials": n_trials, **{f"hp_{k}": v for k, v in res.params.items()},
                               "limiar_media": round(res.thresholds["media"], 4), "limiar_alta": round(res.thresholds["alta"], 4),
                               "calibracao": "cross_venn_abers_5_folds"})
            mlflow.log_metrics({**res.cv_metrics, **res.test_metrics, "cv_pr_auc_selecao": res.cv_pr_auc,
                                "cv_pr_auc_erro_padrao": res.cv_pr_auc_se})
            with tempfile.TemporaryDirectory() as tmp:
                for f in plots(res, tmp):
                    mlflow.log_artifact(f, "graficos")
                seg = segments(res)
                seg.to_csv(os.path.join(tmp, "metricas_por_segmento.csv"), index=False)
                mlflow.log_artifact(os.path.join(tmp, "metricas_por_segmento.csv"), "avaliacao")
                if res.study is not None:
                    res.study.trials_dataframe().to_csv(os.path.join(tmp, "optuna_trials.csv"), index=False)
                    mlflow.log_artifact(os.path.join(tmp, "optuna_trials.csv"), "optuna")
            packaging.log_model(res.calibrated, res.thresholds, dev[RAW_INPUT].head(5))
            print(f"{family:9s} cv_pr_auc={res.cv_pr_auc:.3f} teste_pr_auc={res.test_metrics['test_pr_auc']:.3f} "
                  f"teste_roc_auc={res.test_metrics['test_roc_auc']:.3f}")

    candidate = train.select_candidate(results, GATE["selection"])
    mlflow.set_tags({"regra_selecao": f"{GATE['selection']['rule']} (revisao {GATE['selection'].get('revision', 1)})",
                     "candidato": candidate, "candidato_run_id": run_ids[candidate], "baseline_run_id": run_ids["baseline"]})
    comparison = pd.DataFrame([{"familia": f, "cv_pr_auc": r.cv_pr_auc, "cv_pr_auc_erro_padrao": r.cv_pr_auc_se, **{k: v for k, v in r.test_metrics.items()}}
                               for f, r in results.items()])
    mlflow.log_table(comparison, "comparacao_modelos.json")
    PARENT_RUN_ID = parent.info.run_id

display(comparison[["familia", "cv_pr_auc", "cv_pr_auc_erro_padrao", "test_pr_auc", "test_roc_auc", "test_brier", "test_recall", "test_precision", "test_taxa_sinalizados"]])
print("candidato pela regra pre-definida:", candidate)

# COMMAND ----------

dbutils.jobs.taskValues.set("parent_run_id", PARENT_RUN_ID)
dbutils.jobs.taskValues.set("candidate", candidate)
dbutils.jobs.taskValues.set("candidate_run_id", run_ids[candidate])
dbutils.jobs.taskValues.set("baseline_run_id", run_ids["baseline"])
dbutils.notebook.exit(f"candidato={candidate} run={run_ids[candidate]}")

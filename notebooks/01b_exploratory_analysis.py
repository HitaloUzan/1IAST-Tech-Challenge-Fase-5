# Databricks notebook source
# MAGIC %md
# MAGIC # 01b · Análise exploratória
# MAGIC
# MAGIC **Objetivo:** entender a base PEDE 2022–2025 antes de modelar e justificar, com dados, as escolhas de alvo, features e validação.
# MAGIC
# MAGIC Lê as tabelas `silver_alunos` (aluno-ano) e `gold_treino` (pares *t* → *t+1* com o alvo) criadas pelo notebook 01. Os gráficos e as tabelas-resumo ficam registrados no MLflow, no run `analise_exploratoria`, junto com o commit do código. As funções estão em `src/passos/eda.py` e o mesmo código gera as imagens de `docs/eda/`.
# MAGIC
# MAGIC Só são mostrados dados agregados: nenhum aluno é identificável nos gráficos.

# COMMAND ----------

# MAGIC %pip install -q -r ../requirements.txt

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

import os
import sys
import tempfile

import mlflow

sys.path.insert(0, os.path.abspath("../src"))
from passos import eda  # noqa: E402

for name, default in [("catalog", "workspace"), ("schema", "passos_magicos"), ("experiment", ""), ("git_commit", "local")]:
    dbutils.widgets.text(name, default)
CATALOG, SCHEMA = dbutils.widgets.get("catalog"), dbutils.widgets.get("schema")
EXPERIMENT = dbutils.widgets.get("experiment") or f"/Users/{spark.sql('select current_user()').first()[0]}/passos_magicos_experimentos"
GIT_COMMIT = dbutils.widgets.get("git_commit")

silver = spark.table(f"{CATALOG}.{SCHEMA}.silver_alunos").toPandas()
pairs = spark.table(f"{CATALOG}.{SCHEMA}.gold_treino").toPandas()
tables = eda.summary(silver, pairs)
figures = eda.all_figures(silver, pairs)
print(f"{len(silver)} alunos-ano, {len(pairs)} pares com alvo")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Volume e nulos
# MAGIC
# MAGIC - 860 a 1.156 alunos por ano. Em 2023 e 2024, 8–9% dos alunos não têm INDE nem indicadores (alunos que não completaram a avaliação); eles ficam fora dos pares de treino, porque sem Pedra não há alvo.
# MAGIC - **IPP não existe em 2022** (100% nulo): o modelo aceita o campo ausente e o pipeline avisa.
# MAGIC - **Nota de inglês** falta para 55–67% dos alunos porque só existe da fase 3 em diante: entra como ausente, sem imputar.
# MAGIC - **INDE do ano anterior** falta para quem acabou de entrar (29–41%): ausência aqui significa "aluno novo", e não erro.

# COMMAND ----------

display(tables["alunos_por_ano"])
display(tables["nulos_por_ano_pct"])
display(figures["01_volume_e_nulos"])

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Como a Pedra é definida
# MAGIC
# MAGIC O dicionário de dados (PEDE 2020–2021) descreve faixas de INDE para cada Pedra (Quartzo 2,405–5,506; Ágata 5,506–6,868; Ametista 6,868–8,230; Topázio 8,230–9,294). **Nos dados de 2022–2025 elas não valem**: reproduzem a Pedra da planilha em só 82,4% dos alunos (689 de 3.907 na Pedra errada), enquanto a régua 6 / 7 / 8 reproduz 99,3%.
# MAGIC
# MAGIC - Em 2023 e 2024 a régua bate com a planilha em 100% dos alunos.
# MAGIC - Em 2022, 22 de 860 alunos (2,6%) têm INDE até 0,06 acima do corte e ainda constam na Pedra de baixo (o corte daquele ano parece ter sido ~7,03 e ~8,06).
# MAGIC - Em 2025, 4 alunos têm INDE exatamente 6,0 ou 7,0 e ficaram na Pedra de baixo (corte exclusivo em vez de inclusivo).
# MAGIC
# MAGIC **Decisão:** o alvo usa a régua fixa nos dois anos do par. Assim "queda de Pedra" significa a mesma coisa em todos os anos, e a divergência (26 de 3.907 alunos, 0,7%) fica restrita a quem está colado no corte.

# COMMAND ----------

display(tables["faixas_inde_por_pedra"])
display(figures["02_regua_pedra"])

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Indicadores ao longo dos anos
# MAGIC
# MAGIC - **IAN** só assume poucos valores (2,5 / 5 / 10): é uma nota de adequação de nível, quase categórica.
# MAGIC - **IPS em 2023** tem mediana bem mais baixa que nos outros anos, e **IEG em 2024** tem dispersão muito maior: sinais de mudança na forma de medir, não necessariamente nos alunos.
# MAGIC - **2025** traz IPV e IPS mais espalhados: é o drift que o monitoramento (notebook 04) acusa e o motivo de o teste ser feito fora do tempo, em 2024→2025.
# MAGIC - O INDE é bem mais estável que os indicadores que o compõem.

# COMMAND ----------

display(tables["indicadores_media_por_ano"])
display(figures["03_indicadores_por_ano"])

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Correlação entre indicadores
# MAGIC
# MAGIC IDA, IEG, IPV e IPP andam juntos (0,4–0,7) e todos se correlacionam com o INDE, que é a ponderação deles. IAA (autoavaliação) e IPS (psicossocial) quase não se correlacionam com os demais: trazem informação própria. Por haver colinearidade, a regressão logística usa regularização e a leitura de cada coeficiente isolado deve ser cautelosa.

# COMMAND ----------

display(figures["04_correlacao_indicadores"])

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. O alvo: transições de Pedra
# MAGIC
# MAGIC - Um em cada quatro Ágatas vira Quartzo; um terço dos Topázios cai para Ametista ou menos. Quedas de duas Pedras são raras (1–6%).
# MAGIC - A taxa de queda é estável em 2022→2023 e 2023→2024 (28%) e sobe para 34% em 2024→2025, o par usado como teste. O modelo é avaliado justamente no ano mais difícil, o que torna o resultado mais conservador.
# MAGIC - Com ~30% de positivos, a classe é desequilibrada mas não rara: por isso a métrica principal é a PR-AUC, comparada com a prevalência.

# COMMAND ----------

display(figures["05_transicoes_pedra"])

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Quem cai mais
# MAGIC
# MAGIC - **Distância até o limite da Pedra** é o sinal mais forte: quem está a menos de 0,25 ponto do corte cai em 46% dos casos; quem está a 1 ponto ou mais, em 3%. Isso justificou criar a feature `dist_limite_inferior`.
# MAGIC - **Fases iniciais** (ALFA a 2) caem quase o dobro das fases 5 ou mais. As fases 5+ têm poucos pares (149), por isso o desempenho do modelo nesse grupo é acompanhado à parte no model card.
# MAGIC - **Escola pública** cai mais que privada (32% × 19%). A instituição entra no modelo como contexto, nunca para decidir sobre o aluno.
# MAGIC - Topázio cai mais que Ágata: em parte é regressão à média (quem está no topo tem mais espaço para descer).

# COMMAND ----------

display(tables["taxa_queda_por_segmento"])
display(figures["06_queda_por_segmento"])

# COMMAND ----------

# MAGIC %md
# MAGIC ## 7. Relação de cada entrada com o alvo
# MAGIC
# MAGIC Nenhuma variável isolada explica a queda (todas com |ρ| < 0,25). O INDE do próprio ano tem correlação zero: o que importa é **onde** o aluno está dentro da faixa da Pedra, e não o valor absoluto. Isso explica por que um modelo que combina várias entradas supera o baseline, e por que o ganho é moderado. São associações, não causas: a previsão serve para priorizar uma conversa, não para explicar por que o aluno caiu.

# COMMAND ----------

display(tables["correlacao_com_alvo"])
display(figures["07_correlacao_com_alvo"])

# COMMAND ----------

# MAGIC %md
# MAGIC ## Registro no MLflow

# COMMAND ----------

mlflow.set_experiment(EXPERIMENT)
with mlflow.start_run(run_name="analise_exploratoria") as run:
    mlflow.set_tags({"etapa": "analise_exploratoria", "git_commit": GIT_COMMIT})
    mlflow.log_metrics({"alunos_ano": len(silver), "pares_com_alvo": len(pairs),
                        "taxa_queda_geral": float(pairs["cai_pedra"].mean())})
    with tempfile.TemporaryDirectory() as tmp:
        for name, fig in figures.items():
            fig.savefig(os.path.join(tmp, f"{name}.png"), bbox_inches="tight")
        for name, table in tables.items():
            table.to_csv(os.path.join(tmp, f"{name}.csv"), index=False)
        mlflow.log_artifacts(tmp, artifact_path="eda")
print("run", run.info.run_id)

# Passos Mágicos — MLOps na Databricks (Datathon Fase 5)

Pipeline de Machine Learning reproduzível na Databricks para apoiar a identificação de estudantes da Associação Passos Mágicos que podem precisar de acompanhamento adicional: dados → features → treino → avaliação → registro → deploy → inferência → monitoramento.

> As previsões são sinais de apoio à investigação pedagógica, nunca rótulos definitivos sobre um estudante nem substitutos da avaliação humana.

## Problema

| Item | Definição |
|---|---|
| Pergunta | Qual a chance de o aluno **cair de Pedra** no ano seguinte? |
| Alvo | `cai_pedra = 1` se a Pedra em *t+1* for inferior à Pedra em *t* |
| Unidade de análise | aluno-ano |
| Momento da previsão | fim do ano *t*, após o fechamento do INDE |
| População | alunos com Pedra Ágata, Ametista ou Topázio em *t* e avaliados em *t+1* (Quartzo não tem para onde cair; Casa Mágica 2025 usa outra fórmula de INDE) |
| Validação | temporal: treino 2022→2023, validação 2023→2024, teste 2024→2025 |

A Pedra é derivada do INDE por faixas fixas, idênticas em todos os anos da base (Quartzo < 6, Ágata < 7, Ametista < 8, Topázio ≥ 8).

## Arquitetura de dados

| Camada | Tabela (`workspace.passos_magicos`) | Conteúdo |
|---|---|---|
| Raw | volume `raw` | planilha original |
| Bronze | `bronze_pede_<ano>` | cópia fiel de cada aba |
| Silver | `silver_alunos` | uma linha por aluno-ano, esquema único entre os anos |
| Gold | `gold_features`, `gold_treino` | features do ano *t* e pares com o alvo |
| Qualidade | `dq_resultados` | resultado de cada verificação por execução |

## Estrutura

```
├── databricks.yml              # Declarative Automation Bundle
├── resources/pipeline_job.yml  # job do pipeline (serverless)
├── notebooks/
│   └── 01_data_quality_and_features.py
├── src/passos/
│   ├── data.py                 # leitura e harmonização das abas
│   ├── features.py             # features, alvo e divisão temporal
│   └── quality.py              # verificações de qualidade
├── tests/
└── requirements.txt
```

## Como reproduzir

Pré-requisitos: conta na [Databricks Free Edition](https://www.databricks.com/learn/free-edition), [Databricks CLI](https://docs.databricks.com/dev-tools/cli/install.html) ≥ 0.250 e Python 3.11+.

1. Autentique a CLI (`databricks auth login --host <url-do-workspace>`) ou defina `DATABRICKS_HOST` e `DATABRICKS_TOKEN` como variáveis de ambiente. Nunca grave o token no repositório.
2. Crie o schema e o volume e envie a base:
   ```bash
   databricks schemas create passos_magicos workspace
   databricks volumes create workspace passos_magicos raw MANAGED
   databricks fs cp "BASE DE DADOS PEDE - DATATHON.xlsx" dbfs:/Volumes/workspace/passos_magicos/raw/BASE_DE_DADOS_PEDE_DATATHON.xlsx
   ```
3. Publique e rode o pipeline:
   ```bash
   databricks bundle deploy
   databricks bundle run passos_pipeline
   ```

Testes locais:

```bash
python -m venv .venv && .venv/bin/pip install pandas openpyxl numpy pytest
.venv/bin/python -m pytest -q tests
```

## Dados

Base PEDE 2022–2025 disponibilizada pela FIAP: https://github.com/FIAP/Pos_Tech_DTAT/tree/main/Fase%205/Datathon (não versionada neste repositório). Os nomes já vêm anonimizados; o RA é usado apenas para ligar o aluno entre anos e nunca como feature.

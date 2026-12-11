# Passos Mágicos — MLOps na Databricks (Datathon Fase 5)

Pipeline de Machine Learning reproduzível na Databricks para apoiar a identificação de estudantes da Associação Passos Mágicos que podem precisar de acompanhamento adicional: dados → features → treino → avaliação → registro → deploy → inferência → monitoramento.

> As previsões são sinais de apoio à investigação pedagógica, nunca rótulos definitivos sobre um estudante nem substitutos da avaliação humana.

## Problema

| Item | Definição |
|---|---|
| Pergunta | Qual a chance de o aluno **cair de Pedra** no próximo ciclo do PEDE? |
| Alvo | `cai_pedra = 1` se a Pedra em *t+1* for inferior à Pedra em *t* |
| Unidade de análise | aluno-ano |
| Momento da previsão | fim do ano *t*, após o fechamento do INDE |
| População | alunos Ágata, Ametista ou Topázio em *t*, avaliados em *t+1*. Fora: Quartzo (não há Pedra abaixo; já é prioridade máxima) e Casa Mágica 2025 (INDE com outra fórmula) |
| Validação | CV de 5 folds **agrupada por aluno** nos pares 2022→2023 e 2023→2024; **teste fora do tempo** nos pares 2024→2025 |
| Uso | priorizar conversas e acompanhamento pedagógico; nunca decidir sobre o aluno |

### Por que esse alvo

Todo ano a ONG calcula o **INDE** de cada aluno (nota de 0 a 10 que pondera IAN, IDA, IEG, IAA, IPS, IPP e IPV) e o classifica numa **Pedra**: Quartzo (< 6), Ágata (6 a 7), Ametista (7 a 8) e Topázio (≥ 8). É a faixa que a própria equipe usa para acompanhar o aluno.

| Opção | Por que não / por que sim |
|---|---|
| Ponto de Virada ("Atingiu PV"), sugerido no enunciado | Só está preenchido em 2022 (113 sim, 747 não). Sem outros anos não dá para treinar com o passado e testar no ano seguinte. |
| Pedra do próprio ano | Seria vazamento: a Pedra vem do INDE, que é a ponderação dos indicadores do mesmo ano. O modelo só refaria a conta. |
| Queda do INDE em qualquer valor | Cair de 7,8 para 7,7 não muda nada na prática; mudar de faixa muda o acompanhamento. |
| **Queda de Pedra no ano seguinte** (escolhido) | Observável em todos os anos (1.835 pares), sem vazamento (entradas de *t*, resultado de *t+1*), permite teste fora do tempo e responde a uma pergunta útil: com quem conversar **antes** da queda. Cerca de 30% dos alunos caem por ano. |

A análise exploratória confirmou o sentido da escolha: quem está a menos de 0,25 ponto do limite da Pedra cai em 46% dos casos; a 1 ponto ou mais, em 3%. As faixas fixas (Quartzo < 6, Ágata < 7, Ametista < 8, Topázio ≥ 8) reproduzem a Pedra da planilha em 99,3% dos alunos de 2022–2025; as faixas do dicionário antigo não se aplicam ([análise exploratória](docs/eda.md#2-como-a-pedra-é-definida)).

## Achados de dados que mudaram o projeto

1. **O RA foi reemitido em 2025.** O mesmo código aponta para outro aluno (data de nascimento coincide em 0,2% dos casos). Os alunos de 2025 foram religados aos de 2024 pelo INDE 24 registrado na própria aba (751 de 754; gênero, nascimento e Pedra 24 conferem 100%). A verificação `historico_inde_coerente_no_vinculo` bloqueia o pipeline se isso voltar a acontecer.
2. **As fases foram renumeradas em 2025** (ALFA a 13). Foram levadas à escala 2022–2024 pela tabela oficial de equivalência da ONG.
3. **Outros problemas tratados:** idade de 2023 gravada como data do Excel, `INCLUIR` no INDE de 2024, fase misturada com turma, IPP inexistente em 2022, indicadores com 10,002.

## Resultado

| Modelo | PR-AUC teste | ROC-AUC teste | Recall teste |
|---|---|---|---|
| Baseline | 0,481 | 0,651 | 0,603 |
| **Regressão logística (`@champion`, v2)** | **0,621** | **0,744** | **0,815** |
| LightGBM (Optuna) | 0,567 | 0,682 | 0,711 |
| CatBoost (Optuna) | 0,547 | 0,679 | 0,565 |

Aprovado em todos os critérios do quality gate. A regra de seleção foi revisada uma vez, de forma documentada (regra de 1 erro-padrão), depois que o primeiro candidato foi reprovado. Detalhes, análise por segmento e limitações em [`docs/model_card.md`](docs/model_card.md); evidências exportadas em [`docs/evidencias/`](docs/evidencias/).

## Arquitetura

Detalhes em [`docs/architecture.md`](docs/architecture.md).

| Etapa | Notebook | Saída |
|---|---|---|
| Dados e qualidade | `01_data_quality_and_features` | `bronze_pede_<ano>`, `silver_alunos`, `gold_features`, `gold_treino`, `dq_resultados` |
| Análise exploratória | `01b_exploratory_analysis` | gráficos e tabelas no MLflow (run `analise_exploratoria`); resumo em [`docs/eda.md`](docs/eda.md) |
| Treino e comparação | `02_train_and_evaluate` | runs no MLflow (baseline, regressão logística, LightGBM, CatBoost com Optuna) |
| Gate, registro, deploy | `03_register_and_inference` | versão no Unity Catalog com `@champion`, endpoint `passos-risco-queda-pedra`, tabela `previsoes` |
| Monitoramento | `04_monitoring` | tabela `monitoramento` (PSI, completude, qualidade realizada, saúde do endpoint) |
| Consumo | `app/` (Databricks App) | radar de prioridades e simulação de um aluno via endpoint |

Critérios do quality gate: [`config/quality_gate.yml`](config/quality_gate.yml), definidos e versionados antes do primeiro treino.

## Estrutura

```
├── databricks.yml                 # Declarative Automation Bundle
├── resources/                     # jobs (pipeline e monitoramento) e experimento MLflow
├── config/quality_gate.yml        # critérios de promoção
├── notebooks/                     # 01 dados · 01b análise exploratória · 02 treino · 03 gate/registro/deploy · 04 monitoramento
├── src/passos/
│   ├── data.py                    # leitura, harmonização e religação dos alunos
│   ├── quality.py                 # verificações de qualidade
│   ├── features.py                # entradas, FeatureBuilder (features dentro do modelo) e alvo
│   ├── model.py                   # famílias de modelo, Cross Venn-Abers, métricas
│   ├── eda.py                     # análise exploratória (gráficos e tabelas)
│   ├── train.py                   # Optuna, seleção e quality gate
│   ├── predict.py                 # contrato de entrada, validação, explicação, pyfunc
│   ├── packaging.py               # assinatura e empacotamento MLflow
│   └── monitoring.py              # PSI e qualidade realizada
├── app/                           # Databricks App (Streamlit)
├── scripts/consultar_endpoint.py  # cliente REST
├── scripts/gerar_eda.py           # gera docs/eda/ localmente a partir da planilha
├── tests/                         # testes unitários (inclui test_input_validation.py)
└── docs/                          # arquitetura, model card, plano de monitoramento
```

## Como reproduzir

Pré-requisitos: conta na [Databricks Free Edition](https://www.databricks.com/learn/free-edition), [Databricks CLI](https://docs.databricks.com/dev-tools/cli/install.html) e Python 3.11+.

1. Autentique a CLI (`databricks auth login --host <url-do-workspace>`) ou defina `DATABRICKS_HOST` e `DATABRICKS_TOKEN` no ambiente. Nunca grave o token no repositório.
2. Crie o schema e o volume e envie a planilha:
   ```bash
   databricks schemas create passos_magicos workspace
   databricks volumes create workspace passos_magicos raw MANAGED
   databricks fs cp "BASE DE DADOS PEDE - DATATHON.xlsx" dbfs:/Volumes/workspace/passos_magicos/raw/BASE_DE_DADOS_PEDE_DATATHON.xlsx
   ```
3. Publique e rode o pipeline completo (cerca de 40 min, a maior parte na criação do endpoint):
   ```bash
   databricks bundle deploy
   databricks bundle run passos_pipeline
   ```
4. Consulte o endpoint de fora da Databricks:
   ```bash
   python scripts/consultar_endpoint.py
   ```

Testes locais:

```bash
python -m venv .venv && .venv/bin/pip install pandas==2.2.3 numpy==1.26.4 openpyxl scikit-learn==1.5.2 venn-abers==1.5.4 optuna==4.2.1 matplotlib==3.9.2 pyyaml pytest
.venv/bin/python -m pytest -q tests
```

## Exemplo de chamada

```json
POST /serving-endpoints/passos-risco-queda-pedra/invocations
{"dataframe_records": [{"fase": 3, "idade": 12, "anos_programa": 2, "inde": 7.1, "ian": 10, "ida": 5.8,
  "ieg": 7.0, "iaa": 9.0, "ips": 6.5, "ipp": 7.0, "ipv": 6.8, "nota_mat": 5.5, "nota_por": 6.1,
  "nota_ing": null, "defasagem": 0, "inde_ano_anterior": 7.6, "pedra_rank_ano_anterior": 2,
  "instituicao": "publica"}]}
```

A resposta traz, por aluno: `status`, `erros`, `prob_queda`, `prob_min`/`prob_max` (faixa da calibração), `prioridade` (alta/média/baixa), `fatores` (o que mais pesou, com valor e sentido), `campos_ausentes` e o aviso de uso.

## Limitações do ambiente (Free Edition)

- Só compute serverless; cada notebook instala as versões fixadas em `requirements.txt`.
- Endpoints apenas em CPU; o app para sozinho (cerca de 24 h ligado, ou quando a plataforma desliga a computação). O job `passos-magicos-app-reinicio` confere a cada 2 h e o liga de novo; para ligar na hora: Compute → Apps → passos-magicos-app → Start.
- O TabPFN (modelo fundacional para tabelas) foi avaliado, mas a licença dos pesos exige login interativo, o que impede um pipeline automatizado e reprodutível.

## Dados e privacidade

Base PEDE 2022–2025 disponibilizada pela FIAP: https://github.com/FIAP/Pos_Tech_DTAT/tree/main/Fase%205/Datathon (não versionada aqui). Os nomes já vêm anonimizados; o RA serve apenas para ligar o aluno entre anos e nunca é entrada do modelo; o gênero é usado só para auditar viés. Mais em [`docs/monitoring_plan.md`](docs/monitoring_plan.md).

Nenhum token ou credencial fica no repositório:
- a CLI usa o perfil local (`databricks auth login`);
- o cliente REST lê `DATABRICKS_HOST` e `DATABRICKS_TOKEN` do ambiente;
- o app usa a identidade de serviço da própria Databricks, com permissão só de leitura na tabela `previsoes` e de consulta ao endpoint.

## Próximos passos

1. **Medir a qualidade real:** quando sair o PEDE 2026, comparar as previsões guardadas em `previsoes` com o que aconteceu e rodar o monitoramento.
2. **Revisar os indicadores de 2025 com a equipe pedagógica:** o drift crítico em IAA, IPS e IPV pode ser uma mudança de metodologia. Ajustar o pipeline antes de retreinar.
3. **Fases 5 ou mais:** coletar mais casos ou criar um modelo próprio. Hoje o recall nesse grupo é baixo (4 de 11 quedas encontradas).
4. **Ativar as *inference tables* do endpoint** num workspace que as ofereça, para guardar toda chamada online.
5. **Ouvir a equipe:** registrar se a conversa com o aluno sinalizado aconteceu e o que foi feito. Isso permite medir o efeito do acompanhamento, e não só a previsão.

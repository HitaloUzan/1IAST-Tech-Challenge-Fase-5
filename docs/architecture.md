# Arquitetura

Tudo roda na Databricks Free Edition (serverless), descrito como código no Declarative Automation Bundle (`databricks.yml` + `resources/`).

```mermaid
flowchart LR
    XLSX[(Planilha PEDE<br/>volume raw)] --> B[Bronze<br/>bronze_pede_ano]
    B --> S[Silver<br/>silver_alunos]
    S --> G1[Gold<br/>gold_features]
    S --> G2[Gold<br/>gold_treino]
    S -. verificações .-> DQ[(dq_resultados)]
    G2 -.-> EDA[Análise exploratória<br/>run analise_exploratoria]
    EDA -.-> ML
    G2 --> T[Treino<br/>Optuna + CV por aluno<br/>Cross Venn-Abers]
    T --> ML[(MLflow<br/>runs, métricas,<br/>artefatos, modelos)]
    ML --> QG{Quality gate<br/>config/quality_gate.yml}
    QG -- reprovado --> X[pipeline para]
    QG -- aprovado --> UC[(Unity Catalog<br/>passos_risco_queda_pedra<br/>@champion)]
    UC --> EP[Model Serving<br/>endpoint REST]
    UC --> LOTE[Previsão em lote<br/>tabela previsoes]
    EP --> APP[Databricks App<br/>Streamlit]
    EP --> CLI[scripts/consultar_endpoint.py]
    LOTE --> APP
    LOTE --> MON[Monitoramento<br/>PSI, completude,<br/>qualidade realizada]
    MON --> MT[(monitoramento)]
```

## Componentes

| Componente | Onde | Função |
|---|---|---|
| Job `passos-magicos-pipeline` | `resources/pipeline_job.yml` | 5 tarefas: dados → (análise exploratória, em paralelo) → treino → gate/registro/deploy → monitoramento |
| Job `passos-magicos-monitoramento` | idem | monitoramento semanal (agendado, pausado por padrão para não gastar a cota da Free Edition) |
| Experimento MLflow | `resources/experiment.yml` | um run pai por treino, um run filho por família de modelo, mais os runs `quality-gate` e `deploy-e-inferencia` |
| Modelo registrado | `workspace.passos_magicos.passos_risco_queda_pedra` | versões com descrição, tags (gate, commit, versão da tabela) e alias `@champion` |
| Endpoint | `passos-risco-queda-pedra` | CPU, escala a zero, serve a versão `@champion` |
| App | `app/` | lista de prioridades e simulação de um aluno |

## Decisões

| Decisão | Motivo |
|---|---|
| Alvo = queda de Pedra no ano seguinte | Observável em todos os anos, régua fixa (INDE < 6/7/8, confere com 99,3% da planilha; ver [`eda.md`](eda.md)), ligado ao uso pedagógico. "Atingiu PV" só existe em 2022 |
| Teste fora do tempo (2024→2025) | Simula o uso real: treinar com o passado e prever o ano seguinte |
| CV agrupada por aluno | O mesmo aluno aparece em vários anos; sem agrupar, o modelo "reconheceria" o aluno |
| Engenharia de features dentro do modelo (`FeatureBuilder`) | O endpoint recebe dados brutos e treino e produção executam o mesmo código (sem divergência treino/serviço) |
| Calibração Cross Venn-Abers | Probabilidade calibrada com intervalo: comunica incerteza (pergunta 10 do enunciado) |
| Validação em duas camadas | Assinatura MLflow barra tipo errado e falta de campo obrigatório; o modelo valida faixas e escopo linha a linha |
| Religação dos alunos de 2025 | O RA foi reemitido em 2025; o vínculo é feito pelo INDE 24 da própria aba e checado por uma verificação bloqueante |
| Seleção pela CV, gate no teste | O teste não participa da escolha do modelo: evita escolher "o maior número por conveniência" |

## Limitações do ambiente (Free Edition)

- Só compute serverless; o ambiente padrão traz pacotes antigos, então cada notebook instala `requirements.txt`.
- Endpoints apenas em CPU e em número limitado; o app para sozinho (cerca de 24 h ou por desligamento da plataforma) e o job `passos-magicos-app-reinicio` o religa a cada 2 h.
- Inference tables do endpoint não são usadas: o registro das previsões é feito pela tabela `previsoes` (lote) e pelo log de cada execução no MLflow.

# Roteiro do vídeo (até 5 min)

Antes de gravar: reinicie o app (Compute → Apps → passos-magicos-app → Start). Faça uma chamada de teste no endpoint para tirá-lo do repouso. Deixe abertas, nesta ordem, as abas abaixo. Câmera ligada no canto durante todo o vídeo (o enunciado pede pelo menos uma pessoa do grupo).

| Tempo | Tela | O que mostrar | Fala (resumo) |
|---|---|---|---|
| 0:00–0:25 | Slide 1 (capa) | grupo e título | "Somos Hitalo, Naiara, Pedro e Valter. Construímos um radar que estima quem pode cair de Pedra no próximo ciclo do PEDE, e levamos o modelo até produção na Databricks." |
| 0:25–0:50 | Slide 4 (definição) | alvo, população, momento | "O alvo é observável: a Pedra é uma régua fixa sobre o INDE. A previsão é feita no fim do ciclo e só usa dados daquele ano." |
| 0:50–1:15 | Slides 6 e 7 (análise exploratória) | régua da Pedra e queda por segmento | "A análise exploratória mostrou que as faixas do dicionário antigo não valem: a régua 6, 7 e 8 reproduz 99% das Pedras. E quem cai é quem está colado no corte: 46% contra 3%." |
| 1:15–1:45 | Jobs & Pipelines → passos-magicos-pipeline → última execução | grafo das tarefas verdes; abrir a tarefa 1 e rolar até a tabela de verificações | "Um job faz tudo: qualidade e features, análise exploratória, treino, registro e inferência, monitoramento. São 166 verificações por execução, de tipos a distribuição do alvo." |
| 1:45–2:25 | Experimento passos_magicos_experimentos | expandir treino-passos; abrir o run logreg: parâmetros, métricas, tag git_commit e artefatos | "Comparamos baseline, logística, LightGBM e CatBoost com Optuna. Cada run guarda parâmetros, métricas, artefatos e o commit." |
| 2:25–2:50 | Slide 11 (quality gate) | tabela do gate e o quadro da v1 | "Os critérios foram definidos antes do treino. A primeira versão foi reprovada no recall; a v2 passou em todos." |
| 2:50–3:15 | Catalog → passos_risco_queda_pedra | versões 1 e 2, alias @champion, abrir a v2 | "O modelo aprovado está registrado no Unity Catalog como versão 2, com assinatura de entrada e saída." |
| 3:15–3:50 | Serving → passos-risco-queda-pedra → Query endpoint | enviar o JSON do README; depois trocar ieg para 12 e enviar de novo | "Entrada válida: probabilidade, faixa e fatores. Entrada inválida: recusada com mensagem clara." |
| 3:50–4:35 | App Radar Passos Mágicos | KPIs, filtro de fase, detalhe de um aluno; aba Simular: mexer no IEG e estimar | "A equipe pedagógica vê a lista priorizada e simula um aluno. Toda resposta traz incerteza e o aviso de que é sinal de apoio." |
| 4:35–5:00 | Slide 22 (riscos e próximos passos) | riscos e próximos passos | "O monitoramento já detectou drift em 2025. O próximo passo é medir a qualidade real com o PEDE 2026. Obrigado." |

Dica: grave em 1080p, com o zoom do navegador em 110% para o texto ficar legível, e corte as esperas de carregamento na edição.

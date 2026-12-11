# Plano de monitoramento e governança

## O que é monitorado

| Grupo | Métrica | Limite | Ação |
|---|---|---|---|
| Drift das entradas | PSI de cada campo (referência: pares de treino 2022–2023) | ≥ 0,10 alerta · ≥ 0,25 crítico | revisar o campo com a equipe pedagógica; se for mudança de metodologia, ajustar o pipeline antes de retreinar |
| Drift das previsões | PSI da probabilidade (referência: previsões do teste 2024) e % por prioridade | ≥ 0,10 alerta · variação de 15 p.p. na faixa | mudança nas previsões sem mudança nas entradas indica falha no pipeline |
| Completude | % de alunos com indicadores ausentes · % de linhas inválidas | 15% · 5% | conferir a coleta do PEDE |
| Qualidade realizada | PR-AUC, recall e Brier quando o PEDE do ano seguinte sai | PR-AUC abaixo do gate − 0,10, recall < 0,65, Brier ≥ sem habilidade | retreinar e passar de novo pelo quality gate |
| Operação | endpoint pronto e servindo a versão `@champion` | — | se fora do ar, usar a tabela `previsoes` |
| Operação | latência p95, taxa de erro 4xx/5xx e chamadas por dia do endpoint (métricas do Model Serving) | p95 > 5 s com o endpoint aquecido · erros 5xx > 1% | olhar os logs do servidor do endpoint; a primeira chamada após escala a zero é lenta por desenho |
| Operação | % de respostas com `status = invalido` | > 5% das chamadas | entrada fora do contrato: revisar o cliente que chama, não o modelo |

## Logs e rastreabilidade

- **Execução do pipeline:** cada etapa é uma tarefa do job `passos-magicos-pipeline`, com histórico de execuções e saída dos notebooks.
- **Previsões em lote:** a tabela `previsoes` guarda, por aluno, a entrada, a saída, `modelo`, `modelo_versao` e `executado_em`. Ela só recebe linhas novas (append), então dá para saber qual versão gerou cada previsão.
- **Experimentos:** o MLflow liga cada versão registrada ao run que a treinou: parâmetros, métricas, artefatos, commit do código e versão Delta da tabela de treino.
- **Endpoint:** a aba de métricas e os logs do servidor do Model Serving.
  - As *inference tables* (gravar toda chamada do endpoint numa tabela Delta) seriam o próximo passo.
  - Não foram ativadas na Free Edition; a tabela `previsoes` cumpre esse papel para o lote.
- **Qualidade dos dados:** a tabela `dq_resultados` guarda o resultado de cada verificação por execução.

Os resultados ficam na tabela `monitoramento` (uma linha por métrica e execução) e o job `passos-magicos-monitoramento` pode rodar toda segunda às 7h (agendado e pausado por padrão).

## Por que estes sinais

O próprio dado mostrou os riscos. Em 2025 a ONG renumerou as fases, mudou a forma de calcular a defasagem (o IAN caiu para 38% dos alunos, contra cerca de 12% nos anos anteriores) e reemitiu o RA dos alunos. Os três eventos aparecem como drift de entrada (IAN, defasagem, fase) e foram detectados por verificações. É exatamente o tipo de mudança que o monitoramento precisa pegar antes de afetar as decisões.

## Retreino

1. Gatilho: qualidade realizada crítica ou drift crítico confirmado como mudança real (não erro de dados).
2. O pipeline completo roda de novo com os anos disponíveis; o teste passa a ser o par mais recente.
3. A versão nova só recebe `@champion` se passar no mesmo quality gate. A versão anterior continua registrada e o rollback é trocar o alias.

## Governança e privacidade

- **Dados:** os nomes já vêm anonimizados. O RA é usado apenas para ligar o aluno entre anos e nunca é entrada do modelo. A planilha não é versionada no GitHub.
- **Atributos sensíveis:** o gênero não é entrada do modelo; é usado apenas para auditar se o modelo erra mais com algum grupo (métricas por segmento no MLflow).
- **Credenciais:** o token da Databricks fica fora do repositório (variáveis de ambiente / perfil da CLI). O app usa a identidade de serviço da própria Databricks.
- **Acesso:** o endpoint exige token; o app só lê a tabela `previsoes` e consulta o endpoint.
- **Uso permitido:** priorizar conversas e acompanhamento pedagógico. **Uso proibido:** decidir bolsa, permanência, punição ou qualquer medida sobre o aluno com base apenas na previsão.
- **Comunicação da incerteza:** toda resposta traz a faixa plausível, os fatores, os campos ausentes e o aviso de que é um sinal de apoio.

## Limitações conhecidas

- Quatro anos de dados e cerca de 1.800 pares: pouco para modelos complexos; o ganho sobre o baseline é real mas moderado.
- Mudanças de metodologia da ONG (como em 2025) quebram a comparabilidade entre anos e exigem ajuste no pipeline, não só retreino.
- O modelo não sabe de fatores externos (família, saúde, escola) que podem explicar uma queda.
- Alunos Quartzo e da Casa Mágica estão fora do escopo.

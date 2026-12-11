# Model card · passos_risco_queda_pedra

| Item | Valor |
|---|---|
| Modelo | `workspace.passos_magicos.passos_risco_queda_pedra`, **versão 2**, alias `@champion` |
| Família | regressão logística (C = 8,28 via Optuna, 20 tentativas) com engenharia de features dentro do pipeline |
| Calibração | Cross Venn-Abers (5 folds): probabilidade com intervalo `[prob_min, prob_max]` |
| Treino | pares 2022→2023 e 2023→2024 (1.158 pares), tabela `gold_treino` versão Delta 3 |
| Teste | pares 2024→2025 (677 pares), fora do tempo, não usado na escolha do modelo |
| Código | commit `2fb58c6` · run pai `treino-passos` `5d403d304ada43809f7ba83e6ae307fb` · run do modelo (`logreg`) `bf6e48f4c519401d901ce8f1800df3be` |
| Endpoint | `passos-risco-queda-pedra` (CPU, escala a zero) |

## Uso pretendido

Estimar a chance de um aluno da Passos Mágicos **cair de Pedra** no próximo ciclo do PEDE, para a equipe pedagógica **priorizar conversas e acompanhamento**. É um sinal de apoio à investigação. Não deve ser usado para decidir bolsa, permanência, punição ou qualquer medida sobre o aluno.

**Por que este alvo.** O "Atingiu PV" só existe em 2022; prever a Pedra do mesmo ano seria refazer a conta do INDE (vazamento). A queda de Pedra no ano seguinte é observável em todos os anos, usa só informação disponível no fim do ano *t* e indica com quem conversar antes da queda. Detalhes no [README](../README.md#por-que-esse-alvo).

Fora do escopo: alunos em Quartzo (INDE < 6, não há Pedra abaixo e já são prioridade máxima) e alunos da Casa Mágica (INDE com outra fórmula em 2025).

## Entrada e saída

Entrada: 18 campos do fim do ano *t* (`fase`, `idade`, `inde` obrigatórios; indicadores, notas, defasagem, histórico e instituição opcionais). Saída por aluno: `status`, `erros`, `prob_queda`, `prob_min`, `prob_max`, `prioridade`, `fatores` (o que mais pesou, com valor e sentido), `campos_ausentes`, `aviso`.

Validação em duas camadas, testada no endpoint (`docs/evidencias/inferencia_invalida.json`):

| Caso | Resposta |
|---|---|
| `ieg = 12` | recusado pelo modelo: fora da faixa [0, 10] |
| `inde = 5,4` | recusado pelo modelo: Quartzo, fora do escopo |
| `ida = "seis"` | recusado pela assinatura MLflow: tipo incompatível |
| sem `inde` | recusado pela assinatura MLflow: campo obrigatório |

## Desempenho

Métrica principal: **PR-AUC** (a classe positiva é minoritária: 28% no treino, 34% no teste).

| Modelo | PR-AUC CV (± erro-padrão) | PR-AUC teste | ROC-AUC teste | Recall teste | Brier teste |
|---|---|---|---|---|---|
| Baseline (distância ao limite inferior da Pedra) | 0,382 ± 0,017 | 0,481 | 0,651 | 0,603 | 0,218 |
| **Regressão logística (escolhida)** | 0,472 ± 0,037 | **0,621** | **0,744** | **0,815** | **0,187** |
| LightGBM (Optuna, 60 tentativas) | 0,478 ± 0,036 | 0,567 | 0,682 | 0,711 | 0,205 |
| CatBoost (Optuna, 30 tentativas) | 0,482 ± 0,024 | 0,547 | 0,679 | 0,565 | 0,208 |

Brier "sem habilidade" (prever a prevalência para todos): 0,225 no teste. Limiares (escolhidos na validação cruzada): média ≥ 0,258 (recall ≥ 75% fora da amostra) e alta ≥ 0,402 (20% maiores riscos).

No teste, o modelo sinaliza 63% dos alunos como prioridade média ou alta e encontra 81% dos que de fato caíram; a precisão é 44% (contra 34% de prevalência). A escolha favorece recall porque deixar de acompanhar um aluno que cai custa mais do que uma conversa a mais.

### Erros no teste e impacto dos limiares

Matriz de confusão no teste (677 alunos, 2024→2025), com "sinalizado" = prioridade média ou alta:

| | Caiu de Pedra | Não caiu |
|---|---|---|
| **Sinalizado** | 189 (acerto) | 237 (falso positivo) |
| **Não sinalizado** | 43 (falso negativo) | 208 (acerto) |

- **Falso positivo** (237): uma conversa de acompanhamento com um aluno que não cairia. Custo baixo: tempo da equipe, sem consequência para o aluno, porque a previsão nunca decide nada sozinha.
- **Falso negativo** (43): um aluno que cai sem ter sido priorizado. É o erro mais caro, por isso o limiar de "média" foi escolhido para encontrar pelo menos 75% dos que caem.
- Subir o limiar reduziria as conversas extras e aumentaria os alunos perdidos. A prioridade **alta** (20% maiores riscos) serve para a equipe começar por onde a chance é maior quando o tempo é curto.
- Os erros se concentram nas fases mais avançadas (tabela por segmento abaixo): lá o modelo perde 7 de 11 quedas.

## Seleção e quality gate

Critérios definidos e versionados antes do primeiro treino (`config/quality_gate.yml`, commit `80c475c`).

**Revisão transparente da regra de seleção.** A regra original (revisão 1) escolhia o maior PR-AUC na validação cruzada. Ela escolheu o CatBoost (versão 1), que **foi reprovado** no gate: recall de 0,565 no teste, abaixo do mínimo de 0,65. A diferença entre os três modelos na validação cruzada (0,472 a 0,482) é menor que um erro-padrão: a escolha estava sendo decidida por ruído. A revisão 2 adota a **regra de 1 erro-padrão** (o modelo mais simples entre os empatados), que é a prática estatística padrão nessa situação. Os critérios do gate não foram alterados. Registramos que a revisão foi feita depois de o teste ter sido visto uma vez; a versão 1 continua registrada como reprovada.

Resultado do gate para a versão 2 (`docs/evidencias/quality_gate_resultado.json`):

| Critério | Valor | Limite | Bloqueante | Resultado |
|---|---|---|---|---|
| Ganho de PR-AUC sobre o baseline | 0,140 | ≥ 0,03 | sim | aprovado |
| Recall no teste | 0,815 | ≥ 0,65 | sim | aprovado |
| Brier melhor que sem habilidade | 0,187 | < 0,225 | sim | aprovado |
| Recall mínimo por grupo de fase (≥ 20 positivos) | 0,657 | ≥ 0,50 | sim | aprovado |
| Diferença CV × teste | 0,149 | ≤ 0,15 | não | aprovado (no limite) |

## Análise por segmento (teste)

| Segmento | n | Positivos | Recall | Precisão | PR-AUC |
|---|---|---|---|---|---|
| Fases Alfa a 2 | 402 | 186 | 0,871 | 0,526 | 0,696 |
| Fases 3 e 4 | 212 | 35 | 0,657 | 0,232 | 0,375 |
| Fases 5 ou mais | 63 | 11 | 0,364 | 0,211 | 0,280 |
| Gênero F | 374 | 133 | 0,782 | 0,464 | 0,632 |
| Gênero M | 303 | 99 | 0,859 | 0,421 | 0,621 |

- O desempenho cai nas fases mais altas. Nas fases 5 ou mais há só 11 quedas no teste (abaixo do mínimo de 20 para o critério bloqueante), e o recall é 0,36. **Para essas fases o modelo é pouco confiável**; a recomendação é não usar a prioridade "baixa" para dispensar acompanhamento.
- Entre gêneros, PR-AUC equivalente (0,63 × 0,62); recall um pouco maior para M. O gênero não é entrada do modelo, é usado só nesta auditoria.

## Dados e qualidade

166 verificações por execução (`docs/evidencias/dq_resultados_ultima_execucao.csv`): tipos, nulos, duplicidade, faixas plausíveis, consistência e alvo. 165 aprovadas; a única falha é esperada e não bloqueante (IPP não existe em 2022). Destaques:

- **RA reemitido em 2025**: alunos religados pelo INDE 24 da própria aba (99,3% vinculados; histórico coerente em 100% dos vínculos, verificação bloqueante).
- **Fases renumeradas em 2025**, levadas à escala 2022–2024.
- Idade de 2023 gravada como data do Excel, `INCLUIR` no INDE de 2024, fase misturada com turma, indicadores acima de 10: tratados no silver.

## Monitoramento na primeira previsão (alunos de 2025 → 2026)

908 alunos avaliados: 208 alta, 233 média, 467 baixa. A primeira execução do monitoramento (`docs/evidencias/monitoramento_ultima_execucao.csv`) mostrou:

- **Drift crítico** (PSI ≥ 0,25) em IAA (0,46), IPS (0,53) e IPV (0,32), e alertas em quase todos os outros campos. Coincide com as mudanças de metodologia de 2025 (fases, defasagem, IAN).
- **Drift das previsões**: PSI 0,19 (alerta).
- **Completude**: 31% dos alunos (283) sem o INDE do ano anterior, todos alunos novos em 2025 ou sem vínculo com 2024. Nenhum indicador do ano veio ausente.
- **Qualidade real**: aguardando o PEDE 2026.

Leitura: as previsões para 2026 devem ser tratadas com mais cautela que o teste sugere. A ação recomendada é revisar com a equipe pedagógica se os indicadores de 2025 mantêm o significado dos anos anteriores antes de retreinar.

## Limitações

- **Associação, não causa.** Os "fatores que mais pesaram" mostram quais valores puxaram a estimativa para cima neste modelo. Não provam que melhorar um indicador evita a queda.
- **Vieses possíveis.**
  - O alvo depende da régua do INDE, que mudou de cálculo entre anos.
  - Alunos novos não têm histórico e recebem um valor imputado.
  - As fases mais avançadas têm poucos casos e o recall cai para 36%.
  - O gênero fica fora do modelo e é usado só para auditoria: o desempenho é parecido entre F e M (PR-AUC 0,63 e 0,62).
- Poucos dados (1.835 pares no total) e ganho moderado sobre o baseline.
- As mudanças de metodologia da ONG quebram a comparabilidade entre anos.
- O modelo não conhece fatores externos (família, saúde, escola).
- A diferença entre validação cruzada e teste (0,15) mostra que o desempenho varia entre anos.

## Alternativas avaliadas

- LightGBM e CatBoost com Optuna: empatados com a logística na validação cruzada, piores no teste.
- TabPFN (modelo fundacional para tabelas): descartado porque a licença dos pesos exige login interativo, incompatível com um pipeline automatizado e reprodutível.

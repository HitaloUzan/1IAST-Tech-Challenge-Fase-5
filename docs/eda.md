# Análise exploratória

Base PEDE 2022–2025 (4.092 alunos-ano; 1.835 pares *t* → *t+1* com alvo). O notebook [`01b_exploratory_analysis`](../notebooks/01b_exploratory_analysis.py) roda no pipeline da Databricks e registra gráficos e tabelas no MLflow (run `analise_exploratoria`). As imagens abaixo são geradas pelo mesmo código (`src/passos/eda.py`) com `python scripts/gerar_eda.py`; as tabelas-resumo estão em [`docs/eda/`](eda/). Só há dados agregados.

## Dicionário de dados: o que cada campo é e como foi usado

Fontes: *Dicionário Dados Datathon* (PEDE 2020–2021) e *PEDE: Pontos importantes 2025*, no repositório da FIAP.

| Campo | Significado (dicionário) | Uso no projeto |
|---|---|---|
| **INDE** | Índice do Desenvolvimento Educacional: ponderação de IAN, IDA, IEG, IAA, IPS, IPP e IPV | Entrada do modelo; define a Pedra e, portanto, o alvo |
| **Pedra** | Classificação do aluno pela faixa do INDE (Quartzo, Ágata, Ametista, Topázio) | Base do alvo `cai_pedra` (Pedra *t+1* < Pedra *t*) |
| **IAN** | Indicador de Adequação ao Nível: adequação do aluno à fase ideal | Entrada |
| **IDA** | Indicador de Aprendizagem: média das notas de aprendizagem | Entrada |
| **IEG** | Indicador de Engajamento | Entrada |
| **IAA** | Indicador de Autoavaliação | Entrada |
| **IPS** | Indicador Psicossocial | Entrada |
| **IPP** | Indicador Psicopedagógico (não existe em 2022) | Entrada; ausente em 2022 |
| **IPV** | Indicador de Ponto de Virada | Entrada |
| **Ponto de Virada / Atingiu PV** | Booleano: o aluno atingiu o ponto de virada | **Não usado como alvo**: só preenchido em 2022 (113 sim, 747 não) |
| **Fase** | Nível de aprendizado na Passos Mágicos (ALFA, 1, 2, …) | Entrada, levada à escala 2022–2024 |
| **Turma** | Turma dentro da fase (A, B, C…) | Excluída: não tem significado entre anos |
| **Defasagem** | Diferença entre a fase atual e a fase ideal | Entrada |
| **Notas** (Mat, Por, Ing) | Notas escolares | Entrada; inglês só existe da fase 3 em diante (ausente em 55–67%) |
| **Instituição de ensino** | Escola pública ou privada | Entrada, como contexto |
| **Ano de ingresso** | Ano de entrada na ONG | Vira `anos_programa` |
| **Gênero** | — | **Fora do modelo**; usado só para auditar viés |
| **RA / Nome** | Identificador (nome já anonimizado) | **Fora do modelo**; o RA só liga o aluno entre anos |
| **Destaques e recomendações** | Textos e recomendações das equipes (psicologia, avaliadores) | Excluídos: texto livre e possível informação posterior à avaliação |
| **Rankings (geral, fase, turma)** | Posição do aluno | Excluídos: derivados do INDE do mesmo ano |

## 1. Volume e nulos

![Volume e nulos](eda/01_volume_e_nulos.png)

- 860 a 1.156 alunos por ano. Em 2023 e 2024, 8–9% dos alunos não têm INDE nem indicadores; sem Pedra não há alvo, então ficam fora dos pares de treino.
- **IPP não existe em 2022.** O modelo aceita o campo ausente e a resposta do endpoint lista `campos_ausentes`.
- **Nota de inglês** falta para 55–67%: só existe da fase 3 em diante (ALFA a fase 2 não têm inglês). Entra como ausente, sem imputação manual.
- **INDE do ano anterior** falta para 29–41% (alunos novos): ausência significa "entrou agora", não erro.

## 2. Como a Pedra é definida

![Régua da Pedra](eda/02_regua_pedra.png)

As faixas do dicionário antigo (linhas tracejadas) **não valem** em 2022–2025: reproduzem a Pedra da planilha em só 82,4% dos alunos (689 de 3.907 ficariam na Pedra errada). A régua 6 / 7 / 8 (linhas pretas) reproduz 99,3%.

| Ano | Alunos com Pedra | Divergem da régua 6/7/8 | Onde |
|---|---|---|---|
| 2022 | 860 | 22 (2,6%) | INDE até 0,06 acima do corte (corte do ano ~7,03 e ~8,06) |
| 2023 | 931 | 0 | — |
| 2024 | 1.054 | 0 | — |
| 2025 | 1.062 | 4 (0,4%) | INDE exatamente 6,0 ou 7,0 |

**Decisão:** o alvo usa a régua fixa nos dois anos do par, para "queda de Pedra" significar a mesma coisa em todos os anos. A divergência (0,7%) fica restrita a quem está colado no corte.

## 3. Indicadores ao longo dos anos

![Indicadores por ano](eda/03_indicadores_por_ano.png)

- **IAN** assume poucos valores (2,5 / 5 / 10): é quase categórico.
- **IPS em 2023** tem mediana bem menor que nos outros anos; **IEG em 2024** é muito mais disperso. São sinais de mudança na forma de medir, não necessariamente nos alunos.
- **2025** traz IPV e IPS mais espalhados. É o drift que o monitoramento acusa e o motivo de o teste ser fora do tempo (2024→2025).
- O INDE é mais estável que os indicadores que o compõem.

## 4. Correlação entre indicadores

![Correlação](eda/04_correlacao_indicadores.png)

IDA, IEG, IPV e IPP andam juntos (0,4–0,7) e todos se correlacionam com o INDE. IAA e IPS quase não se correlacionam com os demais e trazem informação própria. Pela colinearidade, a regressão logística é regularizada (`C` ajustado pelo Optuna) e cada coeficiente isolado deve ser lido com cautela.

## 5. O alvo: transições de Pedra

![Transições](eda/05_transicoes_pedra.png)

- 23% das Ágatas viram Quartzo; 34% dos Topázios caem para Ametista ou menos. Quedas de duas Pedras são raras (1–6%).
- A taxa de queda é estável em 2022→2023 e 2023→2024 (28%) e sobe para 34% em 2024→2025, o par de teste. O modelo é avaliado no ano mais difícil.
- Com ~30% de positivos, a classe é desequilibrada mas não rara: a métrica principal é a PR-AUC, comparada com a prevalência.

## 6. Quem cai mais

![Segmentos](eda/06_queda_por_segmento.png)

- **Distância até o limite inferior da Pedra** é o sinal mais forte: 46% de queda a menos de 0,25 ponto do corte, 3% a 1 ponto ou mais. Isso motivou a feature `dist_limite_inferior`.
- **Fases iniciais** (ALFA a 2) caem quase o dobro das fases 5+. As fases 5+ têm só 149 pares, por isso o desempenho nelas é acompanhado à parte no [model card](model_card.md).
- **Escola pública** cai mais que privada (32% × 19%). A instituição entra como contexto, nunca para decidir sobre o aluno.
- Topázio cai mais que Ágata, em parte por regressão à média.

## 7. Relação de cada entrada com o alvo

![Correlação com o alvo](eda/07_correlacao_com_alvo.png)

Nenhuma variável isolada explica a queda (|ρ| < 0,25). O INDE do próprio ano tem correlação zero: importa **onde** o aluno está dentro da faixa, não o valor absoluto. Por isso um modelo que combina as entradas supera o baseline, e o ganho é moderado (PR-AUC 0,62 contra 0,48). São associações, não causas.

## O que a análise mudou no projeto

| Achado | Decisão |
|---|---|
| "Atingiu PV" só existe em 2022 | Alvo trocado para queda de Pedra, observável em todos os anos |
| Faixas do dicionário não batem com os dados | Régua fixa 6 / 7 / 8, documentada e testada |
| Queda concentrada perto do corte | Features de distância aos limites da Pedra |
| Indicadores mudam de escala entre anos, drift em 2025 | Teste fora do tempo (2024→2025) e PSI no monitoramento |
| IPP ausente em 2022, inglês ausente na maioria | Modelo aceita ausentes; endpoint informa os campos faltantes |
| Fases 5+ com poucos casos | Métricas por segmento no model card e alerta nos próximos passos |
| RA reemitido em 2025 (ver [README](../README.md)) | Religação por INDE 24 e verificação bloqueante |

# Relatório crítico — o que funcionou, o que não funcionou, e o que mudou nesta reconstrução

Este documento resume a autoavaliação crítica escrita durante o Hackathon Ibmec_Tech 2026, e marca
explicitamente o que foi revisitado na reconstrução deste repositório fora do Databricks.

## O desafio original

Correlacionar variáveis macroeconômicas (PIB, inflação, câmbio, juros, desemprego) com variáveis
microeconômicas de empresas (ROA, ROE, margem) ao longo de três choques (2015-16, 2020, 2021-22),
respondendo quatro perguntas: identificar os choques via ML, prever PIB e câmbio para 2024, comparar o
Brasil pré/pós-2014, e explicar o comportamento observado.

## O que não saiu como planejado

O desafio previa a FactSet como fonte primária de dados financeiros das empresas. A equipe encontrou
instabilidade técnica de autenticação OAuth com a conta institucional do Ibmec e não conseguiu acesso aos
endpoints necessários dentro do prazo do hackathon. A saída foi uma abordagem híbrida: dados
macroeconômicos via APIs públicas do Banco Central e IBGE, e dados financeiros das empresas via
Fundamentus (que consolida demonstrações oficiais divulgadas à CVM). Essa mesma abordagem foi mantida
nesta reconstrução.

## Avaliação original dos 3 modelos (Databricks/MLflow, maio de 2026)

| Modelo | Métrica original | Avaliação |
|---|---|---|
| Prophet (PIB) | MAE de validação cruzada 1,71% | Bom — changepoints detectados nos 3 choques |
| K-Means (regimes) | Silhouette 0,40 | Parcial — agrupava 2014 com 2020 |
| Regressão (desemprego) | R² treino 0,55, R² teste **-22,5** | Falha crítica no teste |

A nota estimada da equipe para o critério de Modelagem foi 15/25 — "parcial, 1 bom e 2 fracos" — e o
relatório já identificava a causa raiz do problema da regressão: o desemprego médio no treino (2014-2022)
era 11,06%, contra 7,40% no teste (2023-2024), um gap de 3,66 p.p. que reflete mudança estrutural real
(reforma trabalhista de 2017, Auxílio Emergencial, economia de plataformas) — não um bug do modelo.

## Tentativas de melhoria testadas

A versão publicada neste repositório recalculou os três modelos localmente (fora do Databricks, sem
PySpark) e testou, com números reais, as melhorias que o relatório original já mapeava como próximos
passos:

- **Prophet**: reduzir `changepoint_prior_scale` para a faixa 0,1–0,3, validado com holdout real em vez
  de validação cruzada. Resultado: **sem efeito mensurável** — descoberta adicional de que o mecanismo de
  changepoints está essencialmente inativo nessa faixa para esta série (ver README, seção Modelagem).
- **K-Means**: PCA antes da clusterização. A réplica sem PCA já dá Silhouette 0,436, não os 0,40
  originais — mesmo efeito de dado ao vivo vs. fallback do Índice de Miséria (uma das 4 features usadas
  aqui). Com PCA: Silhouette melhora (0,436 → 0,520), alinhamento com os choques reais piora (ARI 0,23 →
  0,20) — trade-off real, não uma correção limpa.
- **Regressão**: Ridge + dummies de período de choque. Resultado: R² de treino melhora, R² de teste
  **piora** (-18,1 → -23,8) — a extrapolação para um regime "pós-choque" nunca visto no treino é
  literalmente impossível para este desenho de features, o que reforça — em vez de esconder — a
  conclusão original de fratura estrutural.

Nenhuma dessas tentativas produziu um modelo "consertado" no sentido de bater metas arbitrárias de R² ou
Silhouette. O valor da reconstrução está em **testar, com números reais, as hipóteses de melhoria que já
tinham sido identificadas** — e reportar honestamente quando elas não se confirmam.

## Checagens de robustez

Diferente da seção anterior (tentativas de mudar a metodologia para melhorar um resultado), estas são
checagens de solidez do que já estava construído — sem alterar nenhum modelo:

- **O K-Means depende da seed?** Testamos 7 seeds diferentes (0, 1, 7, 42, 99, 123, 2024) — Silhouette e
  ARI idênticos em todas. A comparação PCA vs. sem PCA não é ruído de inicialização.
- **A previsão do Prophet bateu com a realidade?** Como este projeto está sendo reconstruído em 2026,
  buscamos o PIB real de 2025–2026 na API IBGE SIDRA (tabela 1621, série com ajuste sazonal) — a mesma
  fonte que o hackathon original considerou inviável de integrar no prazo. A busca é ao vivo (mais
  trimestres aparecerão com o tempo); no momento desta análise, 5 trimestres estavam disponíveis, com MAE
  de 0,88 p.p. contra a realidade, melhor que o holdout interno (1,20 p.p.), mas com um erro grande
  isolado em 2025-Q3 (previu +2,2%, real +0,1%) — ver README e notebook, seção 5.
- **`requirements.txt` funciona do zero?** Testado numa venv nova, isolada do ambiente de desenvolvimento
  — instalação limpa e execução completa do notebook sem erros.
- **A paleta de cores dos gráficos é segura para daltonismo?** O validador de referência exige `node`,
  não disponível durante o desenvolvimento deste projeto. Como alternativa, simulamos deuteranopia e
  protanopia diretamente nas imagens já geradas (gráficos de 3 séries) — as 3 cores permaneceram
  distinguíveis nas duas simulações.
- **O pico do Índice de Miséria mudou de 2021-Q2 para 2021-Q3** nesta reconstrução. Investigamos a causa
  (ver README, seção Limitações) — não é um bug identificável no pipeline, e os valores mensais de IPCA
  batem com a série histórica oficial; a hipótese mais provável é uso de fallback sintético em algum mês
  específico na versão original, não confirmável sem os logs de execução do hackathon.
- **Varredura de outliers no CSV setorial**: além da checagem pontual de plausibilidade (câmbio/commodities
  em 2016, varejo em 2020), fizemos uma varredura sistemática dos 5 valores mais extremos de cada métrica
  em todo o CSV — não só nos pontos que já esperávamos encontrar algo. Isso achou uma anomalia real:
  `margem_liq_setor_pct` de 50,01% para Varejo em 2020-Q3, muito acima de qualquer outro trimestre da
  série (~10% no máximo). Os resultados reais publicados por Magazine Luiza (lucro de R$ 206 milhões
  sobre R$ 8,3 bilhões de receita, margem ≈ 2,5%) e Lojas Renner (prejuízo de R$ 82,9 milhões) no mesmo
  trimestre não sustentam esse número — é quase certamente um erro de dado herdado da coleta original,
  não corrigido nesta reconstrução por falta de acesso à fonte primária. Documentado no README; não afeta
  a métrica usada no achado central (ROA, não margem).

## Nota sobre esta reconstrução

O dashboard Lakeview e o Genie Room do hackathon original não são portáveis para fora do Databricks — os
gráficos deste repositório foram inteiramente regenerados a partir dos dados brutos, e o pipeline foi
reescrito em pandas puro para ser reproduzível localmente, sem qualquer dependência de infraestrutura
proprietária.

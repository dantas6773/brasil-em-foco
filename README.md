<!-- markdownlint-disable MD033 -->

# Brasil em Foco — A Anatomia de Três Choques (2014–2024)

![Python](https://img.shields.io/badge/Python-3.11+-3987e5?logo=python&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-3.x-d95926)
![scikit--learn](https://img.shields.io/badge/scikit--learn-1.9-199e70)
![Prophet](https://img.shields.io/badge/Prophet-Meta-c98500)
![Databricks](https://img.shields.io/badge/origem-Databricks%20%2B%20FactSet-9085e9)

**Como o mercado de commodities se comporta frente a varejo e financeiro em crises macroeconômicas?**

Entre 2014 e 2024 o Brasil passou por três choques — a recessão político-econômica de 2015‑16, a
pandemia de 2020 e a espiral inflacionária de 2021‑22. Este projeto cruza 44 trimestres de dados
macroeconômicos (Banco Central, IBGE) com indicadores financeiros trimestrais de 6 blue chips em 3
setores para testar uma tese: **o câmbio que corroeu o poder de compra do brasileiro é, ao mesmo tempo,
o mecanismo que protege as empresas de commodities — que vendem em dólar e pagam custos em reais.**

> Origem: projeto desenvolvido em equipe no **Hackathon Ibmec_Tech 2026** (Databricks + FactSet). Esta
> versão foi **inteiramente reconstruída fora do Databricks** — o pipeline original rodava em PySpark
> sobre Unity Catalog; aqui foi portado para pandas puro, 100% reproduzível localmente — e os 3 modelos
> foram revisitados com tentativas reais de melhoria sobre os resultados originais.

## O achado central

| Setor | ROA 2014 | ROA 2024 | Variação |
|---|---:|---:|---:|
| 🟢 Commodities (Vale, Petrobras) | -0,21% | +2,23% | **+2,44 p.p.** |
| 🟡 Financeiro (Itaú, Bradesco) | 1,81% | 1,21% | -0,61 p.p. |
| 🔴 Varejo (Renner, Magazine Luiza) | 1,62% | 0,92% | -0,69 p.p. |

O câmbio saiu de R$ 2,35 (2014) para R$ 5,39 (2024, médias anuais reais via BCB) e nunca voltou ao
patamar anterior — a âncora sintética usada originalmente no hackathon estimava R$ 4,95 para 2024; o
dado real ao vivo ficou ainda mais alto, reforçando a tese. Commodities capitalizam essa desvalorização
(receita em dólar, custos em reais); varejo e financeiro sofrem com ela (juros altos, consumo pressionado).

![Câmbio nunca voltou ao patamar de 2014](images/02_cambio.png)
![ROA por setor diverge estruturalmente desde 2020](images/07_roa_setorial.png)

## 📓 [Veja a análise completa no notebook →](notebook/analise.ipynb)

O notebook conta a história de ponta a ponta — ingestão de dados, pipeline, os 3 modelos e a análise
setorial — com código, gráficos e a interpretação de cada resultado. Renderiza direto aqui no GitHub.

## Metodologia

- **Dados macro**: câmbio, Selic e IPCA vêm **ao vivo** da API pública do Banco Central (SGS). PIB
  trimestral, desemprego, formalização e distribuição de renda usam séries ancoradas em valores oficiais
  IBGE/IPEA (a extração ao vivo via IBGE SIDRA já era inviável no prazo do hackathon original, e segue
  fora de escopo aqui).
- **Dados setoriais**: ROA, ROE e margem líquida trimestrais de 6 blue chips (Vale, Petrobras, Itaú,
  Bradesco, Renner, Magazine Luiza), coletados via Fundamentus — a integração direta com a API FactSet
  não funcionou por restrição de acesso da conta institucional durante o hackathon.
- **Pipeline**: a lógica original de agregação e feature engineering (Índice de Miséria, Juros Real,
  classificação de ciclo econômico) rodava em PySpark sobre Databricks Unity Catalog, orquestrada por
  prompts para o Genie Code. Foi portada para `pandas` puro em [`src/brasil_em_foco/`](src/brasil_em_foco/),
  sem depender de nenhuma infraestrutura proprietária.
- **Modelos**: Prophet (projeção de PIB), K-Means (regimes econômicos) e Regressão Linear (desemprego) —
  cada um com uma tentativa real de melhoria sobre a versão original, documentada abaixo.

## Modelagem — o que mudou em relação ao hackathon original

Todas as métricas abaixo são recalculadas nesta reconstrução — nenhuma foi copiada dos relatórios
originais sem revalidar.

### Prophet — projeção do PIB
A versão original usava `changepoint_prior_scale=0.5`. Testamos a faixa 0.1–0.5 sugerida pelo relatório
crítico da equipe usando um **holdout real** (treino até 2022, teste 2023-2024) em vez de validação
cruzada. O erro não mudou (MAE ≈ 1,20 p.p. em toda a faixa) — e a razão é mensurável: o maior ajuste de
tendência (`delta`) em qualquer changepoint testado ficou na casa de 1e-4 ou menor, ou seja, o mecanismo
de changepoints está essencialmente inativo nessa faixa para uma série curta e ruidosa de 44 pontos.
Um teste à parte, adicionando câmbio e juros real como regressores externos (`modelos.testar_prophet_com_regressores`),
reduziu o RMSE do holdout em ~9% — não adotado na previsão final pois projetar essas variáveis 8
trimestres à frente exigiria um modelo cambial próprio. Previsão final: **~1,17% de crescimento do PIB
por trimestre em 2025–2026** (consistente com um "novo normal" mais lento que o pré-2014).

**Validação contra a realidade**: como este projeto está sendo reconstruído em 2026, o PIB real de
2025–2026 já existe — buscamos os trimestres disponíveis na mesma API IBGE SIDRA que o relatório
original considerou inviável, e comparamos com a previsão (5 trimestres no momento desta análise; o
código busca ao vivo, então rodar de novo mais adiante traz mais pontos e pode mudar os números). MAE de
**0,88 p.p.** (melhor que o holdout interno de 1,20 p.p.), acertando a direção em 4 dos 5 trimestres —
mas errando feio em 2025-Q3 (previu +2,2%, real foi +0,1%), a limitação esperada de um modelo que não
incorpora choques não vistos no treino.

### K-Means — regimes econômicos
A versão original clusterizava direto as 4 features padronizadas e reportava Silhouette 0.40, com o
problema de agrupar 2014 no mesmo cluster que 2020. A réplica desta reconstrução (mesmas 4 features, sem
PCA) dá Silhouette 0,436 — não exatamente 0,40, pelo mesmo motivo já discutido no Índice de Miséria e na
Regressão: uma das 4 features (Índice de Miséria) depende do IPCA buscado ao vivo, que diverge levemente
dos valores usados na versão original em alguns meses. Testamos **PCA antes do K-Means**: Silhouette
melhorou de 0,436 para 0,520, mas o alinhamento com os períodos de choque reais (Adjusted Rand Index)
**piorou** de 0,229 para 0,196 — um trade-off real, reportado como está (testado em 7 seeds diferentes;
o resultado é idêntico em todas — não é ruído de inicialização). Um achado interessante emergiu ao
corrigir a rotulagem automática dos clusters (a primeira tentativa, por média de PIB, rotulava
2020-Q3–2022-Q2 como "Crescimento Estável", quando na verdade é o regime de juros reais **negativos** e
maior miséria da série): o algoritmo, sem qualquer instrução sobre a tese, separa o Brasil pré-2020
(câmbio médio R$ 3,52) do pós-2022 (câmbio médio R$ 5,20) — evidência adicional da fratura estrutural.

### Regressão Linear — desemprego
O modelo original (`desemprego ~ PIB + Câmbio + Selic`) tinha R² de teste catastrófico (-22,5) por uma
quebra estrutural real entre treino (2014-2022, desemprego médio 11,1%) e teste (2023-2024, média 7,4%).
A réplica desta reconstrução, com os mesmos dados live-fetched das seções acima, dá R² de teste -18,1 —
não exatamente -22,5, mas a mesma conclusão qualitativa. A partir dessa réplica, testamos Ridge + dummies
de período de choque — o R² de treino melhora (0,46 → 0,54), mas o de teste **piora** (-18,1 → -23,8):
nenhum dos períodos de treino é rotulado "Período Normal pós-choque", então a dummy correspondente no
teste ativa uma categoria sem exemplo equivalente no treino, e a extrapolação
piora. Essa é a mesma conclusão do relatório crítico original, agora testada e confirmada
quantitativamente: **o mercado de trabalho de 2023-2024 mudou de forma estrutural**, e nenhuma combinação
simples dessas variáveis — regularizada ou não — captura essa mudança.

## Limitações conhecidas

- Sem acesso à API FactSet durante o hackathon original (restrição da conta institucional) — dados macro
  vieram do BCB/IBGE, dados setoriais do Fundamentus.
- **Dados setoriais não auditados na fonte**: os cálculos em cima de `data/raw/setorial_roe_roa_margem.csv`
  foram conferidos e batem com os números citados na documentação original do hackathon, mas a coleta em
  si (Fundamentus → CSV) não foi reauditada nesta reconstrução — diferente do arquivo de EBITDA/Receita
  do material original, que foi deliberadamente excluído por conter dados sintéticos assumidos para bancos.
  Fizemos apenas uma checagem de plausibilidade contra fatos históricos conhecidos (não uma auditoria de
  fonte primária): o CSV mostra margem líquida de commodities em -94,8% no 2016-Q1 — consistente com o
  período em que petróleo e minério de ferro atingiram juntos suas mínimas históricas da década — e ROA do
  varejo caindo a quase zero no 2020-Q2 (lockdown) seguido de forte recuperação no 2020-Q3 (retomada do
  e-commerce). Os padrões batem com a história conhecida; os valores exatos, não conferimos linha a linha.
- **Anomalia confirmada nos dados setoriais**: essa mesma varredura encontrou `margem_liq_setor_pct` de
  **50,01%** para Varejo em 2020-Q3 — um valor estruturalmente improvável para o setor (nenhum outro
  trimestre da série passa de ~10%). Os resultados reais publicados pelas duas empresas nesse trimestre
  não sustentam esse número: a Magazine Luiza reportou lucro líquido de R$ 206 milhões sobre receita de
  R$ 8,3 bilhões (margem ≈ 2,5%), e a Lojas Renner reportou **prejuízo** de R$ 82,9 milhões no mesmo
  trimestre — a soma das duas não chega perto de 50%. Não alteramos o valor no CSV (não temos a fonte
  primária para saber qual seria o número correto), mas é quase certamente um erro de dado herdado da
  coleta original do hackathon. Não afeta nenhuma conclusão deste README — a métrica usada no "achado
  central" é ROA, não margem, e o ROA de Varejo em 2020-Q3 (3,00%) é consistente com os resultados reais.
- Margem líquida não está disponível para o setor Financeiro na base de origem (bancos têm estrutura de
  receita não diretamente comparável a margem sobre vendas — deixado em branco, não estimado).
- PIB trimestral, desemprego, formalização e distribuição de renda usam séries ancoradas, não busca ao
  vivo (ver Metodologia) — exceto na validação do Prophet contra o PIB real (seção acima), feita à parte.
- O pico do Índice de Miséria desta reconstrução (2021-Q3, 22,2) diverge do relatório original (2021-Q2,
  ~21,2). Investigamos: a metodologia de agregação é a mesma do prompt original, e os valores mensais de
  IPCA batem com a série histórica oficial — o mais provável é uso de um valor de fallback sintético em
  algum mês da versão original, mas não há como confirmar sem os logs de execução originais (detalhe no
  notebook, seção 4).
- K-Means não teve Silhouette e alinhamento histórico resolvidos simultaneamente por PCA — trade-off
  real, verificado como estável em 7 seeds diferentes, não correção definitiva.
- Regressão do desemprego mantém R² de teste negativo mesmo após a tentativa de melhoria — o que é, como
  discutido, o próprio achado analítico do projeto.

## Como rodar localmente

```bash
git clone <url-deste-repo> && cd brasil-em-foco
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace notebook/analise.ipynb
```

## Estrutura

```
brasil-em-foco/
├── notebook/analise.ipynb          # a análise completa, ponta a ponta
├── src/brasil_em_foco/             # pacote reutilizável (ingestão, pipeline, modelos, setorial, viz)
├── data/                           # dados brutos e processados
├── images/                         # gráficos exportados do notebook
└── docs/relatorio_critico.md       # autoavaliação crítica do projeto original + o que mudou aqui
```

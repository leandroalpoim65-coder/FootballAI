# FootballAI

## Dashboard

Executa `streamlit run app_cloud_v3.py` ou configura esse ficheiro como
entrada no Streamlit Cloud, com `TURSO_DATABASE_URL` e `TURSO_AUTH_TOKEN` nos
secrets. A navegação tem três áreas: **Análise de jogos**, **Agente de odds** e
**Resultados e validação**. Dentro do agente de odds há também uma vista de
**Agente de estratégias**. Os antigos painéis deixaram de aparecer, mas os
dados e scripts históricos não foram apagados.

Na análise, filtra jogos por liga e período e escolhe um encontro para ver os
mercados e o histórico utilizado. Sem data, hora ou histórico suficiente, o
jogo não recebe uma estimativa. As médias de golos do modelo não são xG medido.
As tabelas incluem uma leitura em linguagem simples das probabilidades: se o
evento é estimado acima, abaixo ou ao nível de 50%, e qual resultado 1X2 é o
mais provável individualmente. Na vista de odds, a leitura também compara a
probabilidade do modelo com a probabilidade implícita na odd. São interpretações
das estimativas, não previsões garantidas. O modelo usa uma calibração global
escolhida em desenvolvimento; ainda não foi validada de forma independente.

### Modelo de probabilidades

O modelo reconstruído usa apenas resultados finais anteriores ao jogo. Calcula
forças de ataque e defesa de cada equipa face às médias da liga, combinando
até 20 jogos gerais e 20 jogos no respetivo terreno; a média da liga usa até
50 resultados anteriores. Um modelo Poisson transforma as taxas esperadas em
probabilidades 1X2, totais, ambas marcam e golos por equipa. Não usa odds,
xG, lesões, alinhamentos ou notícias.

O script `research_result_only_goal_models.py` repete uma validação cronológica
com seis colunas dos CSV football-data (`Division`, `MatchDate`, `HomeTeam`,
`AwayTeam`, `FTHome`, `FTAway`). Escolhe a configuração e a escala global de
golos apenas no período de desenvolvimento; depois reporta o período posterior
como holdout. Jogos da mesma data são previstos antes de qualquer resultado
desse dia entrar no histórico. A experiência documentada usou CSV públicos
espelhados pelo repositório `xgabora/Club-Football-Match-Data`, atribuídos a
Football-Data.co.uk; odds e restantes colunas foram ignoradas:

```bash
python research_result_only_goal_models.py --csv CAMINHO_DOS_RESULTADOS.csv
```

O holdout já foi consultado durante a investigação e não é um teste
independente. A melhoria observada não prova que o modelo seja lucrativo ou
que mantenha desempenho futuro. A escala global reduz/eleva ambas as médias
de golos e não equivale a uma calibração independente por liga ou mercado.

Na amostra exploratória de 5.990 jogos E0/E1/E2 (4.405 desenvolvimento,
1.585 holdout), a configuração selecionada usa janela 20, peso casa/fora 0,65
e escala global 1,05. No holdout, os Brier do modelo anterior foram 0,6473
(1X2), 0,2597 (+2,5) e 0,2515 (ambas marcam); no modelo reconstruído foram
0,6387, 0,2513 e 0,2473. Brier menor é melhor. Esta amostra já foi consultada
durante a investigação, logo os valores são exploratórios, não uma estimativa
imparcial do desempenho futuro.

## Agente de odds

Na dashboard `app_cloud_v3.py`, a página **Agente de Odds** compara as
probabilidades experimentais do modelo de golos com as odds atuais da tabela
`multi_market_odds`. Ordena os mercados por valor esperado estimado
(`probabilidade × odd − 1`) ou por probabilidade, sem colocar apostas.

São usados jogos futuros com histórico suficiente e odds com data de observação
válida, anterior ao jogo e com até 24 horas. São suportados 1X2, ambas marcam,
totais de golos e totais por equipa em linhas de meio golo. Odds podem ser
medianas de várias casas. Probabilidades ainda não validadas de forma
independente e valor esperado
positivo não garantem resultados ou lucro.

### Agente especialista em estratégias

A vista **Agente de estratégias** avalia três regras predefinidas a partir das
oportunidades guardadas em `goal_model_shadow` e dos resultados já liquidados.
Separa por data os primeiros 70% para desenvolvimento e os 30% finais para
holdout; exige pelo menos 50 seleções no desenvolvimento, 30 no holdout e ROI
positivo nos dois períodos. O relatório existente baseia-se em previsões
guardadas de versões anteriores do modelo e é mostrado apenas como histórico:
não pode aprovar uma regra para filtrar probabilidades atuais.

É um agente determinístico de simulação, não executa apostas nem aprende uma
estratégia lucrativa. A separação temporal interna não é um teste independente:
os dados podem ter sido usados em pesquisas anteriores, e o modelo, as odds e
as amostras têm limitações.

### Validação histórica exploratória

Uma comparação em 2024/25 e 2025/26 usou resultados anteriores à data de cada
jogo e odds Bet365 históricas de 1X2 e +/-2.5 da Premier League e Championship.
Ao selecionar a opção de maior VE positivo por jogo, a simulação de uma unidade
por seleção perdeu 4,8% em 2024/25 (867 seleções) e 10,3% em 2025/26
(889 seleções). O Brier 1X2 foi 0,633 e 0,644 para o modelo, contra 0,605 e
0,620 para as odds normalizadas sem margem; mais baixo é melhor.

Os resultados são exploratórios, não uma validação independente nem prova de
desempenho futuro: as odds históricas não têm hora exata de observação, podem
não corresponder às odds medianas atuais do feed e nem todos os mercados foram
avaliados. Nenhuma seleção deve ser tratada como recomendação.

Para repetir a avaliação, descarrega os CSV históricos da football-data.co.uk
com odds Bet365 e executa, por exemplo, com os caminhos locais:

```bash
python validate_market_value.py \
  --history E0_2324.csv E1_2324.csv \
  --development E0_2425.csv E1_2425.csv \
  --evaluation E0_2526.csv E1_2526.csv
```

O script compara Brier do modelo e das odds sem margem e simula uma seleção
de VE positivo por jogo. Apenas avalia jogos com histórico e todas as cinco odds
disponíveis; exclui resultados do mesmo dia da previsão.

### Pesquisa de estratégias (experiência, não recomendação)

Foram testadas 54 variantes: peso do modelo Poisson de 25%, 50% ou 100%
(restante vindo das odds normalizadas), odd máxima de 3, 5 ou 100, VE acima
de 0% ou 10%, e mercados 1X2, +/-2.5 ou ambos. Selecionou-se a variante com
melhor retorno na pior das duas épocas de desenvolvimento, exigindo pelo menos
80 seleções em cada época, e depois comparou-se com 2025/26. A época 2022/23
foi usada como histórico inicial, pelo que a amostra difere da comparação anterior.

A melhor variante manteve 100% Poisson e escolheu, entre 1X2 e +/-2.5, o maior
VE positivo por jogo com odd até 5. Retorno por unidade: **-1,92%** em 2023/24
(842 seleções), **-0,88%** em 2024/25 (872) e **-4,56%** em 2025/26 (883).
O agente anterior sem limite de odd obteve, respetivamente, -5,02%, -5,50% e
-11,09%. Nenhuma variante elegível foi lucrativa em ambas as épocas de seleção.

A vista **Estratégia experimental** reproduz a regra escolhida com odds recentes
do feed e exige as cinco odds, mas os dados históricos são de uma única casa e
o feed pode conter medianas de várias casas. As odds históricas não têm hora
exata de recolha. O período 2025/26 já tinha sido consultado em análises
anteriores e não é um teste independente; não há evidência suficiente para
promover a estratégia como lucrativa ou usar os resultados para apostar.

Para repetir a pesquisa com CSV locais:

```bash
python research_market_value.py \
  --history E0_2223.csv E1_2223.csv \
  --development1 E0_2324.csv E1_2324.csv \
  --development2 E0_2425.csv E1_2425.csv \
  --evaluation E0_2526.csv E1_2526.csv
```

### Pesquisa adicional de estratégias

Uma pesquisa exploratória em três divisões inglesas testou 192 variantes de
Poisson, regressão à média da liga, mistura com probabilidades de mercado,
limite de odds, VE mínimo e mercados individuais. A escolha foi feita pelo
melhor retorno na pior época de 2023/24 a 2025/26, com pelo menos 80 seleções
por época. Nenhuma das 160 variantes elegíveis teve lucro nas três épocas.

A melhor foi +2.5 com VE positivo, odd até 3 e modelo Poisson original:
-2,46%, -3,42% e -2,98% nas três épocas de seleção. Em 2026/27 até ao início
de novembro, teve -4,19% em 141 seleções. Este teste posterior é pequeno; as
épocas anteriores também já tinham sido exploradas, e testar muitas variantes
aumenta o risco de encontrar lucro por acaso. Não se alterou a estratégia
existente por causa destes resultados.

Para repetir, coloca os ficheiros football-data `E0_2223.csv` até
`E0_2627.csv`, e os equivalentes `E1` e `E2`, no mesmo diretório:

```bash
python research_alternative_strategies.py CAMINHO_DOS_CSV
```

O script usa os nomes das equipas dos CSV sem normalização de aliases, ordena
empates de data pela ordem dos ficheiros e usa apenas jogos de datas anteriores.
Assim, é uma aproximação independente e pode diferir ligeiramente da dashboard.
As odds são históricas de uma casa, sem hora exata de observação, não as odds
medianas do feed atual.

### Comparação de odds entre casas

Uma pesquisa separada testou 96 regras usando a odd inicial Bet365 e uma
probabilidade de referência calculada a partir das odds médias sem margem de
cada mercado. As regras variaram o mercado, o limite de odd e o VE mínimo,
escolhendo no máximo uma seleção por jogo. A seleção maximizou o pior ROI nas
três épocas inglesas 2023/24–2025/26, com pelo menos 40 seleções por época:
apenas 4 variantes cumpriram esse mínimo.

A melhor regra selecionou a opção 1X2 com maior VE positivo e odd até 10.
As três épocas de seleção deram +3,67% (217 seleções), +15,09% (116) e
+29,30% (74). Em quatro ligas europeias diferentes em 2025/26, deu +5,52%
em 112 seleções; em 2026/27 nas três divisões inglesas, até ao início de
novembro, deu -77,32% em 28 seleções. Um bootstrap simples para o ROI dessas
duas amostras dá, respetivamente, intervalos aproximados de -36,3% a +46,3%
e -100% a -43,0%; não corrigem a seleção entre variantes nem dependências.

O CLV médio observado na amostra europeia foi +5,84% e na amostra inglesa
posterior +5,69%, calculado como odd inicial / odd de fecho - 1. O CLV não
garante lucro. A média pode incluir a própria Bet365; a hora exata de cada
odd e a disponibilidade simultânea das cotações não foram verificadas.
Custos, limites, apostas rejeitadas e restrições não foram simulados. A amostra
inglesa de 2026/27 já foi usada noutra pesquisa, e as ligas europeias são
uma verificação transversal, não temporal. Nada demonstra lucro consistente.

O feed atual guarda odds medianas, não uma cotação individual por casa, pelo
que esta regra **não foi ligada ao agente**. A pesquisa é reproduzível com
CSV football-data locais e apenas a biblioteca padrão:

```bash
python research_market_consensus.py \
  --dev1 E0_2324.csv E1_2324.csv E2_2324.csv \
  --dev2 E0_2425.csv E1_2425.csv E2_2425.csv \
  --dev3 E0_2526.csv E1_2526.csv E2_2526.csv \
  --later E0_2627.csv E1_2627.csv E2_2627.csv \
  --other D1_2526.csv F1_2526.csv I1_2526.csv SP1_2526.csv
```
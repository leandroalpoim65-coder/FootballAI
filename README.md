# FootballAI

## Agente de odds

Na dashboard `app_cloud_v3.py`, a página **Agente de Odds** compara as
probabilidades experimentais do modelo de golos com as odds atuais da tabela
`multi_market_odds`. Ordena os mercados por valor esperado estimado
(`probabilidade × odd − 1`) ou por probabilidade, sem colocar apostas.

São usados jogos futuros com histórico suficiente e odds com data de observação
válida, anterior ao jogo e com até 24 horas. São suportados 1X2, ambas marcam,
totais de golos e totais por equipa em linhas de meio golo. Odds podem ser
medianas de várias casas. Probabilidades não calibradas e valor esperado
positivo não garantem resultados ou lucro.
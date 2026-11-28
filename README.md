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
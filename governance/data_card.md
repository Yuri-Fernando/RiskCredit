# Data card — UCI Default of Credit Card Clients

> Gerado por `src/governance`; estatísticas calculadas do CSV em disco.

- Fonte: UCI Default of Credit Card Clients (Taiwan, 2005) · arquivo `UCI_Credit_Card.csv`
- Linhas: 30.000 · colunas: 25 · alvo: `default` (taxa de default 22,12%)
- Valores ausentes: 0
- Hash dos dados limpos: `c0a916b8f162e71ed3b8d5f0ee1b93c271275b5d7cb6637a3695db764970f442`
- Confere com o model card: sim

## Limpeza aplicada (`src/data/load.py`)

- EDUCATION {0,5,6} → 4 (outros): 345 linhas
- MARRIAGE 0 → 3 (outros): 54 linhas

## Atributos usados só na auditoria de equidade (fora das features)

- SEX: {'1': 11888, '2': 18112}
- MARRIAGE: {'1': 13659, '2': 15964, '3': 377}
- AGE: {'min': 21, 'max': 79, 'median': 34.0}
- EDUCATION: {'1': 10585, '2': 14030, '3': 4917, '4': 468}

## Limitações

- Taiwan, 2005 (crise de cartões): sem validade para carteira brasileira atual.
- 6 meses de histórico e um único alvo; sem data de originação ou safra, logo sem OOT verdadeiro.
- Sem renda, sem bureau; sem identificadores (não há dados pessoais diretos no arquivo).

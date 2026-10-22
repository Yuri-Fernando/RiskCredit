# Model card — riskcredit-pd-12m (v3-20260929)

> Gerado por `src/governance` a partir de `artifacts/champion/` e `reports/v3/`. Evidência de apoio à governança; **não** é certificação de conformidade.

## Identificação

- Champion: **xgboost** · criado em 2026-09-29T00:59:42.510752+00:00
- SHA-256 do artefato (`model.tar.gz`): `0af2121c241ae8587f3c5960da54daf5914680e9a1a78c6f7bb836b84d99a597`
- Alvo: default no mês seguinte (out/2005)
- Estado de aprovação: **PendingManualApproval**
- Classificação de risco: **HIGH** → HUMAN_REVIEW_REQUIRED

## Uso pretendido e fora de escopo

- Uso pretendido: PoC de portfólio — score de PD para simulação de estratégia; NÃO é sistema de concessão real
- Fora de escopo: concessão real de crédito, precificação regulatória, qualquer decisão sobre pessoas sem revisão humana.

## Dados de treino

- Fonte: UCI Default of Credit Card Clients (Taiwan, 2005)
- SHA-256 dos dados: `c0a916b8f162e71ed3b8d5f0ee1b93c271275b5d7cb6637a3695db764970f442` (ver `data_card.md`)
- Features do modelo: 28 (atributos demográficos fora do modelo)

## Desempenho (conjunto de teste, 9.000 contas)

| Métrica | Valor |
|---|---|
| auc | 0,7800 |
| gini | 0,5600 |
| ks | 0,4257 |
| pr_auc | 0,5553 |
| brier | 0,1352 |
| ece | 0,0139 |
| psi_train_test | 0,0003 |

### Champion × challengers

| model | gini | ks | ece | psi_train_test | n_features | latency_ms_per_1k |
|---|---|---|---|---|---|---|
| scorecard | 0,525 | 0,406 | 0,015 | 0,001 | 16 | 0,620 |
| logistic | 0,506 | 0,396 | 0,013 | 0,001 | 28 | 0,610 |
| lightgbm | 0,554 | 0,418 | 0,019 | 0,003 | 28 | 6,680 |
| xgboost | 0,560 | 0,426 | 0,014 | 0,000 | 28 | 1,430 |
| lightgbm_calibrated | 0,555 | 0,421 | 0,009 | 0,003 | 28 | 27,790 |

## Equidade

Estado: **OPEN_INVESTIGATION** · limiar de AIR 0,80

- (significant) AIR 0.563 (IC 95% 0.507–0.631) abaixo de 0.80 para '≤25' vs '26–35' (n=1160)

Detalhes e ressalvas: `bias_assessment.json`.

## Risco

Pontos: 4 · tier por pontos: LIMITED · pisos: FAIR_SIGNIFICANT

- FAIR_SIGNIFICANT: AIR abaixo do limiar com IC inteiro abaixo (amostra suficiente) (+3 pts) [piso HIGH]
- OOT_MISSING: validação fora do tempo (OOT) ausente, registrada no model card (+1 pts)

## Limitações conhecidas

- sem OOT real (dataset sem originação/safra)
- premissas econômicas ilustrativas
- dados de 2005, Taiwan — sem validade para carteira brasileira atual
- Os lotes de monitoramento são simulados a partir do teste; não há produção real.
- Premissas econômicas (LGD, receita, custo) são ilustrativas.

## Como reproduzir

```bash
python run_pipeline_v3.py --governance   # pipeline + governança
python -m src.governance generate          # só governança, sobre artefatos existentes
```

# Cross-sectional portfolio experiment

## Identification and design

- Universe: SPY, QQQ, IWM, EFA, EEM, TLT, IEF, GLD, DBC, VNQ
- Usable sample: 2008-04-16 to 2026-09-01
- Untouched OOS period begins: 2022-01-24
- Target: open t+1 to open t+2 return from signals observed after close t
- Validation: expanding, date-grouped, 2-session purged folds
- Portfolio: volatility-scaled top/bottom 20%, dollar neutral
- Constraints: 1.00 target gross leverage, 25% asset cap
- Costs: 5.0 bps per unit turnover
- Inference: 2,000 paired moving-block paths of length 20

## Predictive evidence

| Model | Pooled OOS R-squared | Mean daily rank IC | Rank-IC t-stat |
|---|---:|---:|---:|
| Random Forest | 0.0032 | 0.0203 | 1.01 |
| Ridge | 0.0016 | 0.0173 | 1.42 |

## Economic evidence after costs

| Strategy | Annual return | Volatility | Sharpe | Max drawdown | Annual turnover |
|---|---:|---:|---:|---:|---:|
| Random Forest L/S | -5.79% | 9.40% | -0.59 | -32.25% | 105.5x |
| Ridge L/S | -8.83% | 10.22% | -0.85 | -43.33% | 319.5x |
| Momentum L/S | -4.98% | 10.62% | -0.43 | -35.40% | 102.1x |
| Equal-weight buy & hold | 10.12% | 12.50% | 0.83 | -20.97% | 0.2x |

## Resampling inference

- P(RF terminal wealth > equal-weight): 0.7%
- P(RF Sharpe > equal-weight): 0.5%
- P(RF terminal wealth > Ridge): 76.7%
- 95% interval for RF minus equal-weight annual return: [-29.37%, -3.19%]

## Scientific interpretation

The correct claim is conditional: this experiment estimates whether a predeclared,
low-capacity nonlinear learner adds cross-sectional information and portfolio value on
this fixed ETF universe. It does not identify a structural risk premium. Static ETF
membership reduces single-stock survivorship and delisting problems but introduces its
own design limitation: this is a multi-asset allocation laboratory, not a CRSP-scale
individual-equity replication. Bootstrap inference addresses dependent sampling error,
not future regime changes, market impact, borrow recalls, taxes, or research multiplicity.

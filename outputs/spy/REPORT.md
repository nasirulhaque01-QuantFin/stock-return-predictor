# Experiment report: SPY

## Design

- Sample: 2005-04-05 to 2026-07-22 (5,358 usable decisions)
- Forecast target: return from open t+1 to open t+2, using information available after close t
- Estimator: Random Forest with temporally ordered, embargoed cross-validation
- Test protocol: expanding-window refits every 63 sessions; final 25% held out
- Trading rule: long/flat/short outside +/-5.0 bps
- Costs: 5.0 bps per unit turnover
- Uncertainty: 2,000 paired moving-block bootstrap paths, block length 20
- Features: 28 price, momentum, moving-average, RSI, volatility, range, and volume signals

## Predictive results

| Measure | Value |
|---|---:|
| OOS R-squared vs zero | 0.0097 |
| OOS R-squared vs historical mean | 0.0070 |
| RMSE | 0.010676 |
| Pearson information coefficient | 0.0844 |
| Spearman information coefficient | -0.0055 |
| Directional accuracy | 54.48% |

## Economic results

| Measure | RF strategy (net) | Buy & hold (net) |
|---|---:|---:|
| Annual return | 2.70% | 14.16% |
| Annual volatility | 10.54% | 17.01% |
| Sharpe ratio | 0.305 | 0.863 |
| Maximum drawdown | -12.32% | -26.29% |
| HAC t-stat of daily mean | 0.934 | 2.248 |

The HAC t-stat of strategy minus buy-and-hold returns is -1.859.

## Monte Carlo inference

- Probability strategy terminal wealth exceeds buy & hold: 4.3%
- Probability strategy Sharpe exceeds buy & hold: 7.6%
- Median annualized return difference: -11.61%
- 95% interval for annualized return difference: [-26.02%, 1.75%]

## Interpretation discipline

This is a conditional historical experiment, not evidence of a deployable anomaly. The
bootstrap quantifies sampling uncertainty under approximately stationary dependence; it
does not model structural breaks, data-vendor revisions, market impact, borrow constraints,
taxes, or hyperparameter-selection multiplicity. A live claim requires locked specifications,
new forward data, and a benchmark appropriate to the intended mandate.

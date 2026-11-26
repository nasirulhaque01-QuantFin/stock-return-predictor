# Stock Return Predictor

This project asks whether daily price and volume features can forecast the next executable open-to-open return. It includes a single-asset timing study and a ten-ETF panel study that compares Random Forest, Ridge, and momentum.

## Results

In the panel study, Random Forest reached 0.0032 pooled out-of-sample R², compared with 0.0016 for Ridge. With a 5 basis point turnover cost, the Random Forest long–short portfolio returned −5.79% annualized, while equal-weight buy-and-hold returned 10.12%. The study separates forecast accuracy from after-cost portfolio performance.

## Run

Use Python 3.10 or newer in a virtual environment. The panel command downloads price data and caches them locally.

```bash
python -m pip install -r requirements.txt
python -m pytest -q
stock-portfolio-research --quick
```

For the full panel experiment, run `stock-portfolio-research` without `--quick`. For the single-asset command and input options, run `stock-return-predictor --help`.

## Evidence

- [Panel experiment write-up](outputs/portfolio/REPORT.md)
- [Panel diagnostics](outputs/portfolio/portfolio_diagnostics.png)
- [Single-asset experiment write-up](outputs/spy/REPORT.md)

# Conservative Asset Portfolio

An experimental, regime-aware asset-allocation research project. It combines macroeconomic and market features, Temporal Convolutional Network (TCN) return forecasts, ensemble uncertainty estimates, and a constrained mean-variance optimizer with turnover costs.

> This repository is for research and education only. It is not investment advice, an offer, or a recommendation to trade any security. Historical simulations are not indicative of future results. Validate assumptions, data licensing, transaction costs, taxes, liquidity, and operational constraints independently before using any output.

## Strategy Overview

The investable universe contains GLD, TIP, VNQ, LQD, TLT, a three-month Treasury-bill proxy, and a fed-funds deposit proxy. The pipeline:

1. Downloads adjusted price data from Yahoo Finance and macroeconomic series from FRED.
2. Builds lagged macro, momentum, and volatility features.
3. Retrains one TCN ensemble per asset in each walk-forward training window.
4. Detects a macro regime and applies portfolio weight limits.
5. Optimizes expected return and momentum against covariance risk and turnover costs.
6. Produces primary-period and optional stress-period backtests.

The implementation is a research prototype, not a production trading system. In particular, it does not submit orders, manage brokerage accounts, or guarantee data availability.

## Requirements

- Python 3.10 or newer
- A FRED API key only when the local FRED source CSV files are unavailable

Create an environment and install dependencies:

```bash
python -m venv .venv
.venv\\Scripts\\activate  # Windows PowerShell
pip install -r requirements.txt
```

Copy `.env.example` as a local reference if desired, but export the key in the shell rather than loading it automatically:

```powershell
$env:FRED_API_KEY = "your_fred_api_key"
```

Never commit a real API key, `.env` file, downloaded data, model checkpoint, or generated result.

## Running a Backtest

Run the complete pipeline:

```bash
python main.py
```

To omit the stress period:

```bash
python main.py --skip-stress-test
```

Raw downloads are written to `data/raw/`; engineered data is written to `data/processed/`; models and output charts are written to `artifacts/`. These directories are intentionally ignored by Git so that the repository remains source-only and avoids redistributing third-party data.

## Data Sources

- [Yahoo Finance](https://finance.yahoo.com/) via `yfinance` for market prices.
- [FRED](https://fred.stlouisfed.org/) via `fredapi` for macroeconomic series.

Review each provider's terms, licensing, timeliness, and data-revision policy before use. FRED and Yahoo Finance data can change over time, so results may not exactly reproduce prior runs.

## Reproducibility and Limitations

Seeded TCN ensembles improve repeatability, but numerical results may still differ by operating system, package version, hardware, data revision, and solver availability. The defaults in `config.py` are research parameters, not calibrated live-trading settings. The model has not been audited for production use.

## Repository Hygiene

Before pushing a public repository, run:

```bash
git status
git grep -n -I -i -E "api.?key|secret|token|password"
```

If a credential was previously committed, remove it from repository history and revoke it at the provider. `.gitignore` only prevents future additions; it cannot remove files already committed.

## License

Released under the [MIT License](LICENSE).

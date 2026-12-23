# Portfolio tail risk

[Interactive case study](https://daksh1511.github.io/cvar-portfolio-risk/) · [Request details by email](mailto:dakshmprajapati@utexas.edu?subject=Request%20for%20details%20%E2%80%93%20Portfolio%20tail%20risk)

## What happens on the worst trading days?

A portfolio built from 498 eligible stocks held 31 positions. I tested whether its protection held up after the training year ended.

**34.3%** lower estimated tail loss than the index in the test window.

Our four-person team formulated the problem in Gurobi. I revisited the same adjusted prices with an independent SciPy linear program, added a 5% position cap and compared the result with equal weights.

On 249 daily observations from 2025, the optimizer allocated 100% of capital without shorting, subject to a 0.02% minimum in-sample mean daily return. I fixed the target weights for the next 174 daily observations, January 5 through September 14, 2026.

## Interpretation

The index uses a price series and the stocks use adjusted closes. The universe can reflect survivor bias. The simulation omits fees, taxes and trading costs. The 99% estimate rests on fewer than two full days of tail mass.

## Reproduction

Run from the project directory in a fresh Python 3.13 environment. Install dependencies with `python -m pip install -r requirements.txt`. Keep existing outputs in a separate copy before rerunning.

Use daily Yahoo Finance adjusted closes from your own permitted data source. Place 2025.csv and 2026.csv in private/prices. Each needs a date index in its first column, ^GSPC and one column per symbol. Use the same constituent snapshot for both periods. The study used 503 candidate symbols and excluded five using 2025 data alone. The script stops if a retained asset has missing test values.

    python risk.py private/prices

The study excludes the cross-year return. The 95% objective uses fractional tail weighting and the sensitivity check compares 90% and 99% at the same allocations. A 3,000-draw paired bootstrap resamples five-day circular blocks conditional on the fitted weights. Changing the snapshot or using revised prices can change the answer. The original notebook and market data remain offline. The summary in metrics.json contains aggregate results only.

# Hedging an LNG Cargo That Can Still Switch: Simple vs Smart on the Europe–Asia Real Option

Most US LNG cargoes can go to Europe or, for a higher shipping cost, to Asia. That choice makes them hard to hedge, because the trader doesn't know which price the cargo will earn. This project asks whether a smarter hedge makes more than a simple one, and whether it protects the cargo better.

The simple hedge is rolling intrinsic, a common trading rule that hedges Asia only once Asia pays enough to switch. The smarter hedges cover part of the cargo earlier: the option formulas of Bachelier and Kirk, and a pull-back hedge that expects unusual price gaps to close. The pull-back hedge was added after the other results were known. All of them, and no hedge, were run weekly on 94 hypothetical cargoes, one a month from April 2019 to January 2027. Each result is the profit after fees compared with committing to the better market on day one. Downside is the typical size of the losses, with gains counted as zero.

![Average gain and downside of each hedge, in the crisis and in all other months](report/summary.png)

**What it finds**

- In the 2021–23 gas crisis all three smarter hedges made more than the simple one. Kirk made about $3.5 million a cargo more than rolling intrinsic, but its downside was also larger. This is one crisis, and its dates were set after the first results.
- In the other 72 months all three made $0.1 million to $0.2 million less per cargo, with slightly smaller downside.
- On average profit, Kirk matches rolling intrinsic if about one cargo in 28 meets a crisis like that, or one in eight on a cautious reading.
- No smarter hedge was reliably better on both profit and protection.
- These figures value European sales at TTF, the Dutch gas price. On 45 of the cargoes repriced at European LNG futures, no smarter hedge beat rolling intrinsic. On twelve crisis cargoes at delivered LNG prices, Kirk's lead falls from $5.6 million to as little as $0.9 million, although its downside is then the smaller of the two. That gap in downside could be chance.

These are backtest results for one stated strategy. The [report](report/LNG_CargoHedging_Report.pdf) gives the ranges, the checks, and the limits.

## Contents

| Folder | What is in it |
|---|---|
| `report/` | The report (PDF and LaTeX source) and its figures |
| `code/lnghedge/` | Contract calendars, cargo timelines, hedging engine, waiting against committing, fair-market and invented-market simulators |
| `code/run_step*.py` | Scripts for the main steps of the analysis |
| `code/tests/` | Tests |
| `R/recheck.R` | The main results rebuilt independently in base R |
| `results/` | Printed output and simulation tables that contain no market data |

## Run it

The prices are licensed Bloomberg data and are not included. A script makes example prices in the same format so the code can be run:

```
pip install -r requirements.txt
cd code
python make_example_prices.py
python -m pytest tests
python run_step3.py
python run_step4.py
python run_step5.py
python run_step24_waiting.py
python run_step38_rolling_intrinsic.py
python run_step47_pull_back.py main
python run_step50_final_focus.py
python run_step51_review_checks.py
Rscript ../R/recheck.R ../data/clean/prices_by_delivery.csv ../data/clean/recheck.csv
```

To use real prices, put a table with the columns `date, delivery, jkm, ttf, eulng` (dollars per MMBtu) in `data/clean/prices_by_delivery.csv`, or set `LNG_DATA` to another folder.

A few scripts also read public files that are not included, such as the US Department of Energy cargo records.

Built with Python (NumPy, SciPy, pandas, and Matplotlib) and R.

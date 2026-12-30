# Hedging a Cargo That Can Still Switch: US LNG and the Europe–Asia Real Option

A US LNG cargo that can still go to Europe or Asia is harder to hedge than one with a fixed buyer, because the trader doesn't know which price it will earn. This project tests a common trading rule, rolling intrinsic, which hedges Asia only once Asia pays enough to switch, against two option formulas that hedge part of the cargo earlier: Bachelier's, which moves the gap between the two prices in dollars, and Kirk's, which moves each price by its own percentage. It covers 94 monthly cargoes delivered from April 2019 to January 2027, and the last 45 of those months again at a European LNG price. Each rule is measured against committing to the better market on day one, after fees.

![Average result under the main strategy, after fees](report/sources.png)

**What it finds**

- In normal markets the smarter hedge didn't help. On the 72 cargoes outside the crisis, Kirk earned $0.04 per MMBtu less than rolling intrinsic and Bachelier $0.05 less. Their losses were a little smaller, but that difference could be chance.
- On the last 45 delivery months, repriced at European LNG, Kirk and rolling intrinsic tied to the nearest cent.
- In the crisis Kirk earned $0.95 per MMBtu more than rolling intrinsic, about $3.5 million a cargo. This is one crisis, its dates were set after seeing the first results, and it is priced on TTF, which was far above the price of delivered LNG at the time. Random price histories give a lead this large about 1% of the time, so it needed an unusual path.
- The lead came from cargoes the simple rule never hedged. Asia never paid enough for rolling intrinsic to trade on 16 of the 22 crisis cargoes, and those 16 account for all of Kirk's lead.
- The smarter hedges also had larger losses in the crisis, although the ranges just include zero.

These are backtest results for one stated strategy. The [report](report/LNG_CargoHedging_Report.pdf) gives the ranges, the checks, and the limits.

## Contents

| Folder | What is in it |
|---|---|
| `report/` | The report (PDF and LaTeX source) and its figures |
| `code/lnghedge/` | Contract calendars, cargo timelines, hedging engine, waiting against committing, fair-market and invented-market simulators |
| `code/run_step*.py` | One script per step of the analysis |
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
Rscript ../R/recheck.R ../data/clean/prices_by_delivery.csv ../data/clean/recheck.csv
```

To use real prices, put a table with the columns `date, delivery, jkm, ttf, eulng` (dollars per MMBtu) in `data/clean/prices_by_delivery.csv`, or set `LNG_DATA` to another folder.

A few scripts also read public files that are not included, such as the US Department of Energy cargo records.

Built with Python (NumPy, SciPy, pandas, and Matplotlib) and R.

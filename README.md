# How Much Does LNG Flexibility Really Pay? Hedging the Europe–Asia Destination Option

A US LNG cargo can be sold in Europe or Asia, and its owner can decide late. This project asks how much of that choice's value a trader could have kept after hedging and trading costs. For each cargo it compares waiting, with the choice hedged in futures, against committing to the better region three months ahead. It covers 94 monthly cargoes delivered from April 2019 to January 2027, and the last 45 of those months again at a European LNG price.

![Model value and actual result of waiting](report/sources.png)

**What it finds**

- Waiting earned $1.02 per MMBtu on the 22 cargoes hedged during the gas crisis, $0.06 on the other 72, and lost $0.01 on the 45 later cargoes.
- Almost all of the crisis gain came from the futures hedge, because the cargoes rarely changed region. About half of it came from simply holding the first day's position, so the result depended on which way prices moved.
- Outside the crisis, waiting earned far less than the option model's value. Trading fees took about half of the difference there. On the later cargoes, prices moved less than the past year had suggested.
- Hedging with a European LNG future instead of TTF lowered downside for all six hedges tested, partly because the cargo is assumed to sell at that contract's price. Hedge size, trading frequency, and model mattered less reliably.

These are backtest results for one stated strategy, and the crisis is a single episode priced on TTF, which was far above the price of delivered LNG at the time. The [report](report/LNG_CargoHedging_Report.pdf) gives the ranges, the checks, and the limits.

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
Rscript ../R/recheck.R ../data/clean/prices_by_delivery.csv ../data/clean/recheck.csv
```

To use real prices, put a table with the columns `date, delivery, jkm, ttf, eulng` (dollars per MMBtu) in `data/clean/prices_by_delivery.csv`, or set `LNG_DATA` to another folder.

A few scripts also read public files that are not included, such as the US Department of Energy cargo records.

Built with Python (NumPy, SciPy, pandas, and Matplotlib) and R.

# How Much Does LNG Flexibility Really Pay? Hedging the Europe–Asia Destination Option

A US LNG cargo can be sold in Europe or Asia, and its owner can decide late. This project asks how much of that choice's value a trader could have kept after hedging and trading costs. For each cargo it compares waiting, with the choice hedged in futures, against committing to the better region three months ahead. It covers 94 monthly cargoes delivered from April 2019 to January 2027, and the last 45 of those months again at a European LNG price.

![Model value and actual result of waiting](report/sources.png)

**What it finds**

- Outside the crisis, a trader kept about a third of the model's value. Waiting and hedging earned $0.06 per MMBtu on those 72 cargoes against a model value of $0.19, and would have lost money at twice the assumed fee. The last 45 delivery months, repriced at European LNG, lost $0.01 against a model value of $0.29.
- It paid far more in the crisis, but much of that was direction. Waiting earned $1.02 on the 22 cargoes hedged during the gas crisis, almost all of it from futures. Holding the first day's position alone made $0.58, so over half of the gain came from prices moving the right way.
- A change of region was worth a lot when it happened. The better region changed for 22 of the 94 cargoes, 20 of them outside the crisis, and the new region typically paid about $1.4 million a cargo more among those 22, before hedging and fees.
- The hedging contract mattered more reliably than the model. On the 45 repriced cargoes, replacing TTF with a European LNG contract lowered downside for all six hedges tested, partly because the cargo is assumed to sell at that contract's price. Hedge size, trading frequency, and model mattered less reliably.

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

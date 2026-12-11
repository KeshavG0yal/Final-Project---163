# How Interest Rates and Inflation Relate to Sector Stock Returns and Bank Earnings, 2000–2025

CSE 163 final project by Keshav Goyal.

This project asks how changes in the federal funds rate and inflation relate
to the returns of the nine original S&P 500 sector ETFs, and whether four
large U.S. banks earn more (and see better stock returns) when rates are
higher. All results and figures in the report are produced by the code in
this repository.

## Setup

1. Install Python 3.9 or newer.
2. From the root of this repository, install the required libraries:

   ```
   pip install -r requirements.txt
   ```

   This installs `pandas`, `numpy` (installed with pandas), `scipy`,
   `matplotlib`, `seaborn`, `requests`, `yfinance`, and `flake8`.

No API keys or accounts are needed.

## Data

The cleaned data is already included in the `data/` folder, so **you do not
need to download anything** to reproduce the results:

| File | Contents | Source |
|------|----------|--------|
| `data/macro.csv` | Monthly federal funds rate, CPI, `rate_change`, `cpi_yoy` (2000–2025) | FRED |
| `data/prices_daily.csv` | Daily adjusted closing prices for 9 sector ETFs, SPY, JPM, BAC, WFC, C | Yahoo Finance |
| `data/sec_raw.csv` | Every net interest income value found in the banks' SEC filings, before cleaning | SEC EDGAR API |
| `data/bank_nii.csv` | Cleaned net interest income, one row per bank per quarter | SEC EDGAR API |

To download fresh copies yourself (needs an internet connection; takes about
a minute), run `python download_data.py`. This overwrites the files in
`data/`. Yahoo Finance prices can change slightly over time as dividend
adjustments are updated, so newly downloaded data may give slightly different
numbers than the report.

## Files

| File | What it does |
|------|--------------|
| `download_data.py` | Downloads the data from FRED (public CSV links), Yahoo Finance (`yfinance`), and the SEC EDGAR Company Facts API, cleans it, and saves the four CSV files in `data/`. The SEC cleaning (removing repeated filings, keeping 3-month values, computing Q4 from yearly totals) is in `clean_nii`. |
| `eda.py` | Loads and joins the data (used by `analysis.py` too), and runs the exploratory data analysis: dataset sizes, missing values, summaries, assumption checks for the statistical tests, and the EDA figures. |
| `analysis.py` | **The main program.** Answers research questions 1–4 with correlations, bootstrap confidence intervals, Spearman correlations, Welch's t-tests, permutation tests, and Bonferroni corrections. Prints the results, saves them as CSV tables, and makes the result figures. |
| `test_eda.py` | Tests for `download_data.py` and `eda.py` on small hand-made datasets. |
| `test_analysis.py` | Tests for `analysis.py` on small hand-made datasets. |
| `requirements.txt` | The libraries to install. |

## How to reproduce the results

Run these commands from the root of the repository:

1. **Run the tests** (each should end with a "passed" message):

   ```
   python test_eda.py
   python test_analysis.py
   ```

2. **Run the analysis** (takes about 5 seconds):

   ```
   python analysis.py
   ```

   This prints the results for each research question and saves:
   - `results/rq1.csv` to `results/rq4.csv`: the result tables used in the report
   - `results/figures/rq1_correlations.png`, `rq1_scatter.png`: RQ1 figures
   - `results/figures/rq2_excess.png`, `rq2_growth.png`: RQ2 figures
   - `results/figures/rq3_inflation.png`: RQ3 figure
   - `results/figures/rq4_banks.png`: RQ4 figure

3. **(Optional) Rerun the exploratory data analysis:**

   ```
   python eda.py
   ```

   This prints the EDA summaries and saves `results/figures/fig1.png` to
   `fig8.png` (rates and inflation, rate moves, sector growth, sector
   returns, bank income, SEC cleaning, returns by inflation, and income vs.
   rate).

4. **(Optional) Check code style:** `flake8 *.py` should print nothing.

All random steps (bootstrap and permutation tests) use a fixed seed (163), so
the numbers are the same every time.

## Notes

- Run every command from the repository root, because the code reads from
  `data/` and writes to `results/` using relative paths.
- The figures are saved to files rather than shown in windows, so the code
  also works on machines without a display.

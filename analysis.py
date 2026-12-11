"""
Keshav Goyal
CSE 163 Final Project

Answers the four research questions using the CSV files in data/ (made by
download_data.py) and the loading and joining functions in eda.py.

  RQ1: correlation of each sector's monthly return with the monthly change
       in the federal funds rate
  RQ2: each sector's return compared to SPY in the 2015-2018 and 2022-2023
       rate-hiking periods
  RQ3: sector returns in high-inflation vs. low-inflation months
  RQ4: bank net interest income vs. the federal funds rate, and income
       growth vs. the bank stock's return compared to SPY

Every statistical test is checked with a method that does not assume
normal data (bootstrap confidence intervals or a permutation test), and
p-values are compared to a Bonferroni-corrected cutoff. Results are printed,
saved as CSV files in results/, and plotted in results/figures/.
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

import eda

RESULTS_DIR = "results"
FIG_DIR = os.path.join(RESULTS_DIR, "figures")
N_RESAMPLES = 10000
SEED = 163
ALPHA = 0.05
# A monthly change in the federal funds rate of at least this many
# percentage points counts as a "large move" (emergency cuts and the
# fastest 2022 hikes). RQ1 is rerun without these months as a check.
LARGE_MOVE = 0.4
# A one-quarter change in net interest income bigger than this (in percent)
# comes from a bank changing size (an acquisition or an accounting change
# that adds assets to the balance sheet), not from interest rates. These
# quarters are left out of the RQ4 growth tests.
SIZE_JUMP = 30.0
CYCLES = {"2015-2018": ("2015-12", "2018-12"),
          "2022-2023": ("2022-03", "2023-07")}
BLUE = "#257de0"
ORANGE = "#f47230"
AQUA = "#00b894"
GRAY = "#8a8a8a"


def bonferroni_cutoff(n_tests, alpha=ALPHA):
    """
    Returns the p-value cutoff for n_tests tests at an overall
    significance level of alpha.
    """
    return alpha / n_tests


def pearson_arrays(x, y):
    """
    Takes two 2D arrays of the same shape and returns the Pearson
    correlation of each pair of rows. Used to compute many bootstrap
    correlations at once.
    """
    xc = x - x.mean(axis=1, keepdims=True)
    yc = y - y.mean(axis=1, keepdims=True)
    top = (xc * yc).sum(axis=1)
    bottom = np.sqrt((xc ** 2).sum(axis=1) * (yc ** 2).sum(axis=1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return top / bottom


def bootstrap_corr_ci(x, y, n_resamples=N_RESAMPLES, seed=SEED):
    """
    Returns a 95% bootstrap confidence interval (low, high) for the Pearson
    correlation of x and y. Each resample draws len(x) (x, y) pairs with
    replacement. This does not assume the data is normal.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_resamples, len(x)))
    r = pearson_arrays(x[idx], y[idx])
    r = r[~np.isnan(r)]
    low, high = np.percentile(r, [2.5, 97.5])
    return float(low), float(high)


def permutation_test(a, b, n_resamples=N_RESAMPLES, seed=SEED):
    """
    Two-sided permutation test for a difference in means between groups a
    and b. Shuffles the group labels n_resamples times and returns the share
    of shuffles with a mean difference at least as large (in absolute
    value) as the real one. Adds one to the top and bottom so the p-value is
    never exactly 0.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    observed = abs(a.mean() - b.mean())
    combined = np.concatenate([a, b])
    rng = np.random.default_rng(seed)
    count = 0
    for _ in range(n_resamples):
        shuffled = rng.permutation(combined)
        diff = shuffled[:len(a)].mean() - shuffled[len(a):].mean()
        if abs(diff) >= observed:
            count += 1
    return (count + 1) / (n_resamples + 1)


def cumulative_return(returns):
    """
    Takes a Series of period returns in percent and returns the total
    compounded return over all periods, in percent.
    """
    return float(((1 + returns / 100).prod() - 1) * 100)


def correlation_row(x, y):
    """
    Returns a dict with the Pearson correlation of x and y, its p-value,
    a 95% bootstrap confidence interval, and Spearman's rank correlation
    and its p-value. Pairs with a missing value are dropped first.
    """
    df = pd.DataFrame({"x": x, "y": y}).dropna()
    r, p = stats.pearsonr(df["x"], df["y"])
    low, high = bootstrap_corr_ci(df["x"], df["y"])
    rho, rho_p = stats.spearmanr(df["x"], df["y"])
    return {"n": len(df), "r": float(r), "p": float(p), "ci_low": low,
            "ci_high": high, "spearman": float(rho),
            "spearman_p": float(rho_p)}


def rq1(joined):
    """
    For each sector, correlates monthly return with rate_change. Returns a
    DataFrame sorted from most to least positive correlation. A sector is
    'significant' if its p-value is below the Bonferroni cutoff for nine
    sectors and its bootstrap interval does not include 0. As a check, the
    correlation is also computed without months where the rate moved by
    LARGE_MOVE or more (r_without_large, p_without_large).
    """
    cutoff = bonferroni_cutoff(len(eda.SECTORS))
    small = joined[joined["rate_change"].abs() < LARGE_MOVE]
    rows = []
    for sector in eda.SECTORS:
        row = correlation_row(joined["rate_change"], joined[sector])
        row["sector"] = sector
        row["name"] = eda.SECTOR_NAMES[sector]
        excludes_zero = row["ci_low"] > 0 or row["ci_high"] < 0
        row["significant"] = row["p"] < cutoff and excludes_zero
        r_small, p_small = stats.pearsonr(small["rate_change"],
                                          small[sector])
        row["r_without_large"] = float(r_small)
        row["p_without_large"] = float(p_small)
        rows.append(row)
    result = pd.DataFrame(rows).set_index("sector")
    return result.sort_values("r", ascending=False)


def rq2(returns, macro):
    """
    For each hiking period in CYCLES, computes each sector's total return,
    SPY's total return, and the difference (excess return). Also reports
    how much the federal funds rate rose in each period. A sector 'flipped'
    if its excess return has a different sign in the two periods.
    """
    rows = []
    for sector in eda.SECTORS:
        row = {"sector": sector, "name": eda.SECTOR_NAMES[sector]}
        for label, (start, end) in CYCLES.items():
            window = returns.loc[start:end]
            sector_total = cumulative_return(window[sector])
            spy_total = cumulative_return(window["SPY"])
            row["return_" + label] = sector_total
            row["excess_" + label] = sector_total - spy_total
        rows.append(row)
    result = pd.DataFrame(rows).set_index("sector")
    first, second = ["excess_" + label for label in CYCLES]
    result["flipped"] = np.sign(result[first]) != np.sign(result[second])

    summary = {}
    rates = macro.set_index(macro["date"].dt.to_period("M"))["fedfunds"]
    for label, (start, end) in CYCLES.items():
        window = returns.loc[start:end]
        summary[label] = {
            "months": len(window),
            "rate_before": float(rates[pd.Period(start) - 1]),
            "rate_after": float(rates[pd.Period(end)]),
            "spy_return": cumulative_return(window["SPY"])}
    return result, summary


def rq3(joined):
    """
    For each sector, compares mean monthly return in high-inflation and
    low-inflation months with Welch's t-test and a permutation test. A
    sector is 'significant' only if both p-values are below the Bonferroni
    cutoff for nine sectors.
    """
    cutoff = bonferroni_cutoff(len(eda.SECTORS))
    high = joined[joined["inflation"] == "high"]
    low = joined[joined["inflation"] == "low"]
    rows = []
    for sector in eda.SECTORS:
        h = high[sector].dropna()
        lo = low[sector].dropna()
        t, p = stats.ttest_ind(h, lo, equal_var=False)
        perm_p = permutation_test(h, lo)
        rows.append({"sector": sector, "name": eda.SECTOR_NAMES[sector],
                     "n_high": len(h), "n_low": len(lo),
                     "mean_high": float(h.mean()),
                     "mean_low": float(lo.mean()),
                     "difference": float(h.mean() - lo.mean()),
                     "t": float(t), "welch_p": float(p),
                     "permutation_p": perm_p,
                     "significant": p < cutoff and perm_p < cutoff})
    return pd.DataFrame(rows).set_index("sector")


def add_rate_change(nii):
    """
    Adds 'rate_change_q', the change in the quarterly average federal funds
    rate from each bank's previous quarter.
    """
    nii = nii.sort_values(["bank", "quarter"]).reset_index(drop=True)
    nii["rate_change_q"] = eda.quarter_change(nii, "avg_fedfunds")
    return nii


def rq4(nii):
    """
    For each bank, computes three correlations (each with a p-value, a
    bootstrap interval, and Spearman's correlation):
      level:  net interest income vs. the average federal funds rate
      change: quarterly income growth vs. the change in the rate
      stock:  quarterly income growth vs. the stock's return minus SPY's
    'significant' uses the Bonferroni cutoff for four banks and requires the
    bootstrap interval to exclude 0. Quarters where income changed by more
    than SIZE_JUMP percent are left out of the two growth tests.
    """
    cutoff = bonferroni_cutoff(len(eda.BANKS))
    nii = add_rate_change(nii)
    jump = nii["nii_growth"].abs() > SIZE_JUMP
    nii.loc[jump, "nii_growth"] = np.nan
    pairs = {"level": ("avg_fedfunds", "nii"),
             "change": ("rate_change_q", "nii_growth"),
             "stock": ("nii_growth", "excess_return")}
    rows = []
    for bank in eda.BANKS:
        df = nii[nii["bank"] == bank]
        for test, (x, y) in pairs.items():
            row = correlation_row(df[x], df[y])
            row["bank"] = bank
            row["test"] = test
            excludes_zero = row["ci_low"] > 0 or row["ci_high"] < 0
            row["significant"] = row["p"] < cutoff and excludes_zero
            rows.append(row)
    return pd.DataFrame(rows).set_index(["bank", "test"])


def style_axes(ax):
    """
    Light, recessive grid and no top or right border.
    """
    ax.grid(axis="x", color="#e0e0e0", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)


def plot_rq1(result, path):
    """
    Horizontal bar chart of each sector's correlation with rate changes,
    with 95% bootstrap confidence intervals as error bars.
    """
    df = result.iloc[::-1]
    labels = [s + " (" + n + ")" for s, n in zip(df.index, df["name"])]
    err = [df["r"] - df["ci_low"], df["ci_high"] - df["r"]]
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.barh(labels, df["r"], xerr=err, color=BLUE, height=0.6,
            error_kw={"ecolor": "#444444", "capsize": 3, "linewidth": 1})
    ax.axvline(0, color="#444444", linewidth=0.8)
    ax.set_title("Correlation of Monthly Sector Returns with Rate Changes, "
                 "2000-2025")
    ax.set_xlabel("Pearson correlation with monthly change in federal "
                  "funds rate\n(bars: 95% bootstrap confidence interval)")
    style_axes(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_rq1_scatter(joined, sector, path):
    """
    Scatter plot of one sector's monthly return against the monthly change
    in the federal funds rate, with large-move months highlighted, to show
    which months drive the correlation.
    """
    large = joined["rate_change"].abs() >= LARGE_MOVE
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.scatter(joined.loc[~large, "rate_change"],
               joined.loc[~large, sector], s=14, color=BLUE, alpha=0.6,
               label="Rate moved less than " + str(LARGE_MOVE) + " points")
    ax.scatter(joined.loc[large, "rate_change"], joined.loc[large, sector],
               s=30, color=ORANGE, edgecolor="white",
               label="Rate moved " + str(LARGE_MOVE) + " points or more")
    labeled = joined[large & (joined[sector].abs() > 10)]
    for i, (month, row) in enumerate(labeled.iterrows()):
        ax.annotate(str(month), (row["rate_change"], row[sector]),
                    xytext=(6, 6 if i % 2 == 0 else -10),
                    textcoords="offset points", fontsize=8)
    ax.axhline(0, color="#444444", linewidth=0.8)
    ax.axvline(0, color="#444444", linewidth=0.8)
    ax.set_title(sector + " (" + eda.SECTOR_NAMES[sector] + ") Monthly "
                 "Return vs. Rate Change, 2000-2025")
    ax.set_xlabel("Monthly change in federal funds rate (percentage "
                  "points)")
    ax.set_ylabel("Monthly return (%)")
    ax.legend(loc="lower right")
    ax.grid(color="#e0e0e0", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_rq2(result, path):
    """
    Grouped bar chart of each sector's return minus SPY's return in the two
    hiking periods.
    """
    labels = list(CYCLES)
    y = np.arange(len(result))
    fig, ax = plt.subplots(figsize=(8, 5))
    for i, (label, color) in enumerate(zip(labels, [BLUE, ORANGE])):
        ax.barh(y + (0.2 if i == 0 else -0.2), result["excess_" + label],
                height=0.38, color=color, label=label + " hiking period")
    ax.set_yticks(y)
    ax.set_yticklabels([s + " (" + n + ")" for s, n in
                        zip(result.index, result["name"])])
    ax.invert_yaxis()
    ax.axvline(0, color="#444444", linewidth=0.8)
    ax.set_title("Sector Return Minus SPY Return During Rate Hikes")
    ax.set_xlabel("Excess total return over the period (percentage points)")
    ax.legend(loc="lower right")
    style_axes(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_rq3(result, path):
    """
    Grouped bar chart of mean monthly return in low- and high-inflation
    months for each sector.
    """
    y = np.arange(len(result))
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(y - 0.2, result["mean_low"], height=0.38, color=BLUE,
            label="Inflation 4% or lower (" +
            str(int(result["n_low"].iloc[0])) + " months)")
    ax.barh(y + 0.2, result["mean_high"], height=0.38, color=ORANGE,
            label="Inflation above 4% (" +
            str(int(result["n_high"].iloc[0])) + " months)")
    ax.set_yticks(y)
    ax.set_yticklabels([s + " (" + n + ")" for s, n in
                        zip(result.index, result["name"])])
    ax.invert_yaxis()
    ax.axvline(0, color="#444444", linewidth=0.8)
    ax.set_title("Average Monthly Sector Return by Inflation Level")
    ax.set_xlabel("Mean monthly return (%)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2,
              frameon=False)
    style_axes(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_rq4(result, path):
    """
    Grouped bar chart of the three RQ4 correlations for each bank, with
    95% bootstrap confidence intervals as error bars.
    """
    tests = [("level", "Income vs. rate level", BLUE),
             ("change", "Income growth vs. rate change", ORANGE),
             ("stock", "Income growth vs. stock return minus SPY", AQUA)]
    x = np.arange(len(eda.BANKS))
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for i, (test, label, color) in enumerate(tests):
        df = result.xs(test, level="test").loc[eda.BANKS]
        err = [df["r"] - df["ci_low"], df["ci_high"] - df["r"]]
        ax.bar(x + (i - 1) * 0.27, df["r"], width=0.25, color=color,
               label=label, yerr=err,
               error_kw={"ecolor": "#444444", "capsize": 3,
                         "linewidth": 1})
    ax.set_xticks(x)
    ax.set_xticklabels(eda.BANKS)
    ax.axhline(0, color="#444444", linewidth=0.8)
    ax.set_title("Bank Net Interest Income and Interest Rates, 2008-2025")
    ax.set_ylabel("Pearson correlation\n(bars: 95% bootstrap interval)")
    ax.set_xlabel("Bank")
    ax.legend(fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.17),
              ncol=3, frameon=False)
    ax.grid(axis="y", color="#e0e0e0", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_hiking_growth(returns, path):
    """
    Line chart of the growth of $1 in each sector and SPY during each
    hiking period, side by side, so the reader can see how the period
    totals in the RQ2 chart came about.
    """
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for ax, (label, (start, end)) in zip(axes, CYCLES.items()):
        window = returns.loc[start:end]
        growth = (1 + window / 100).cumprod()
        start_row = pd.DataFrame(1.0, columns=growth.columns,
                                 index=[pd.Period(start) - 1])
        growth = pd.concat([start_row, growth])
        growth.index = growth.index.to_timestamp(how="end")
        for sector in eda.SECTORS:
            ax.plot(growth.index, growth[sector], color=GRAY, linewidth=1,
                    alpha=0.6)
        ax.plot(growth.index, growth["SPY"], color="black", linewidth=2,
                label="SPY (market)")
        best = growth[eda.SECTORS].iloc[-1].idxmax()
        worst = growth[eda.SECTORS].iloc[-1].idxmin()
        ax.plot(growth.index, growth[best], color=BLUE, linewidth=2,
                label="Best: " + best)
        ax.plot(growth.index, growth[worst], color=ORANGE, linewidth=2,
                label="Worst: " + worst)
        ax.set_title(label + " hiking period")
        ax.set_xlabel("Month")
        ax.legend(fontsize=8, loc="upper left")
        ax.grid(color="#e0e0e0", linewidth=0.8)
        for side in ["top", "right"]:
            ax.spines[side].set_visible(False)
        ax.tick_params(axis="x", labelrotation=30)
    axes[0].set_ylabel("Value of $1 at start of period\n(gray: other "
                       "sectors)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def size_jumps(nii):
    """
    Returns the bank-quarters left out of the RQ4 growth tests because
    income changed by more than SIZE_JUMP percent in one quarter.
    """
    jump = nii[nii["nii_growth"].abs() > SIZE_JUMP]
    return jump[["bank", "quarter", "nii_growth"]].reset_index(drop=True)


def run_analysis(data_dir=eda.DATA_DIR, results_dir=RESULTS_DIR):
    """
    Runs all four research questions, saves result tables and figures, and
    returns the results in a dict.
    """
    fig_dir = os.path.join(results_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    data = eda.load_data(data_dir)
    returns = eda.monthly_returns(data["prices"])
    joined = eda.join_returns_macro(returns, data["macro"])
    nii = eda.join_nii_rates(data["bank_nii"], data["macro"],
                             data["prices"])

    results = {"rq1": rq1(joined), "rq3": rq3(joined), "rq4": rq4(nii)}
    results["rq2"], results["rq2_summary"] = rq2(returns, data["macro"])

    for key in ["rq1", "rq2", "rq3", "rq4"]:
        results[key].to_csv(os.path.join(results_dir, key + ".csv"))
    plot_rq1(results["rq1"], os.path.join(fig_dir, "rq1_correlations.png"))
    plot_rq1_scatter(joined, results["rq1"].index[0],
                     os.path.join(fig_dir, "rq1_scatter.png"))
    results["size_jumps"] = size_jumps(nii)
    results["n_large_moves"] = int(
        (joined["rate_change"].abs() >= LARGE_MOVE).sum())
    plot_rq2(results["rq2"], os.path.join(fig_dir, "rq2_excess.png"))
    plot_hiking_growth(returns, os.path.join(fig_dir, "rq2_growth.png"))
    plot_rq3(results["rq3"], os.path.join(fig_dir, "rq3_inflation.png"))
    plot_rq4(results["rq4"], os.path.join(fig_dir, "rq4_banks.png"))
    return results


def main():
    plt.switch_backend("Agg")
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 20)
    results = run_analysis()
    for key in ["rq1", "rq2", "rq3", "rq4"]:
        print("=====", key.upper(), "=====")
        print(results[key].round(4))
    print("Hiking periods:", results["rq2_summary"])
    print("Large-move months left out of the RQ1 check:",
          results["n_large_moves"])
    print("Quarters left out of the RQ4 growth tests:")
    print(results["size_jumps"].round(1))
    print("Tables saved in", RESULTS_DIR, "and figures in", FIG_DIR)


if __name__ == "__main__":
    main()

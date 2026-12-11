"""
Keshav Goyal
CSE 163 Final Project

Tests for analysis.py, using small datasets whose correct answers were
worked out by hand.
"""
import numpy as np
import pandas as pd

import analysis
import eda


def close(a, b, tol=1e-9):
    """
    Returns True if a and b are within tol of each other.
    """
    return abs(a - b) < tol


def test_bonferroni_cutoff():
    """
    Nine tests at 0.05 means each test needs p < 0.05 / 9.
    """
    assert close(analysis.bonferroni_cutoff(9), 0.05 / 9)
    assert close(analysis.bonferroni_cutoff(4), 0.0125)


def test_pearson_arrays():
    """
    A row that rises with the other row has r = 1; one that falls has
    r = -1. These match np.corrcoef.
    """
    x = np.array([[1.0, 2.0, 3.0], [1.0, 2.0, 3.0], [1.0, 5.0, 2.0]])
    y = np.array([[2.0, 4.0, 6.0], [3.0, 2.0, 1.0], [2.0, 1.0, 7.0]])
    r = analysis.pearson_arrays(x, y)
    assert close(r[0], 1.0) and close(r[1], -1.0)
    assert close(r[2], np.corrcoef(x[2], y[2])[0, 1])


def test_bootstrap_corr_ci():
    """
    For perfectly correlated data every resample has r = 1 (resamples
    where all points are the same have no r and are skipped), so the
    interval is (1, 1). For unrelated random data the interval should
    contain 0.
    """
    x = np.arange(20)
    low, high = analysis.bootstrap_corr_ci(x, 3 * x + 2, n_resamples=500)
    assert close(low, 1.0) and close(high, 1.0)
    rng = np.random.default_rng(0)
    low, high = analysis.bootstrap_corr_ci(rng.normal(size=200),
                                           rng.normal(size=200),
                                           n_resamples=500)
    assert low < 0 < high


def test_permutation_test():
    """
    Two groups with identical values give p = 1, because every shuffle
    has a difference at least as large as the real difference of 0. Two
    groups that do not overlap at all give a very small p.
    """
    same = analysis.permutation_test([1, 2, 3, 4], [1, 2, 3, 4],
                                     n_resamples=200)
    assert close(same, 1.0)
    apart = analysis.permutation_test(list(range(20)),
                                      list(range(100, 120)),
                                      n_resamples=200)
    assert apart < 0.01


def test_cumulative_return():
    """
    +10% then -10% compounds to 1.1 * 0.9 - 1 = -1%, not 0%.
    """
    assert close(analysis.cumulative_return(pd.Series([10.0, -10.0])),
                 -1.0)
    assert close(analysis.cumulative_return(pd.Series([50.0, 100.0])),
                 200.0)


def make_returns_and_macro():
    """
    Monthly returns (all 0%) and a flat federal funds rate covering both
    hiking periods, so single months can be changed in each test.
    """
    months = pd.period_range("2015-01", "2023-12", freq="M")
    returns = pd.DataFrame(0.0, index=months,
                           columns=eda.SECTORS + ["SPY"])
    macro = pd.DataFrame({"date": months.to_timestamp(),
                          "fedfunds": 1.0})
    return returns, macro


def test_rq2():
    """
    XLE gains 10% in a month inside the first period (SPY flat), so its
    excess return is +10. In the second period it loses 5% while SPY
    gains 5%, so its excess return is (-5) - 5 = -10 and it flipped. A
    big gain outside both periods must be ignored.
    """
    returns, macro = make_returns_and_macro()
    returns.loc[pd.Period("2016-06"), "XLE"] = 10.0
    returns.loc[pd.Period("2022-06"), "XLE"] = -5.0
    returns.loc[pd.Period("2022-06"), "SPY"] = 5.0
    returns.loc[pd.Period("2020-01"), "XLK"] = 50.0
    result, summary = analysis.rq2(returns, macro)
    assert close(result.loc["XLE", "excess_2015-2018"], 10.0)
    assert close(result.loc["XLE", "excess_2022-2023"], -10.0)
    assert result.loc["XLE", "flipped"]
    assert close(result.loc["XLK", "return_2015-2018"], 0.0)
    assert summary["2015-2018"]["months"] == 37
    assert summary["2022-2023"]["months"] == 17


def test_rq1_and_rq3():
    """
    When every sector's return is exactly 2 * rate_change, every
    correlation is 1 and significant. For RQ3, months 1-10 are high
    inflation with returns 2 to 20 (mean 11) and months 11-30 are low
    inflation with returns 22 to 60 (mean 41), so the difference is -30.
    """
    n = 30
    rate_change = np.linspace(-0.3, 0.3, n)
    joined = pd.DataFrame({"rate_change": rate_change})
    for sector in eda.SECTORS:
        joined[sector] = 2 * rate_change
    result = analysis.rq1(joined)
    assert np.allclose(result["r"], 1.0)
    assert result["significant"].all()

    values = 2.0 * np.arange(1, n + 1)
    joined = pd.DataFrame({"inflation": ["high"] * 10 + ["low"] * 20})
    for sector in eda.SECTORS:
        joined[sector] = values
    result = analysis.rq3(joined)
    assert close(result.loc["XLB", "mean_high"], 11.0)
    assert close(result.loc["XLB", "mean_low"], 41.0)
    assert close(result.loc["XLB", "difference"], -30.0)
    assert result.loc["XLB", "n_high"] == 10


def test_add_rate_change():
    """
    The change in the rate is only computed between back-to-back
    quarters: 2008Q3 -> 2009Q1 skips 2008Q4, so that change is missing.
    """
    nii = pd.DataFrame({"bank": ["A"] * 4,
                        "quarter": ["2008Q2", "2008Q3", "2009Q1",
                                    "2009Q2"],
                        "avg_fedfunds": [2.0, 1.5, 0.2, 0.1]})
    result = analysis.add_rate_change(nii)
    assert np.isnan(result.loc[0, "rate_change_q"])
    assert close(result.loc[1, "rate_change_q"], -0.5)
    assert np.isnan(result.loc[2, "rate_change_q"])
    assert close(result.loc[3, "rate_change_q"], -0.1)


def test_rq4_size_jumps():
    """
    Income that rises with the rate gives a level correlation of 1. A
    one-quarter jump of more than SIZE_JUMP percent (an acquisition) is
    listed by size_jumps and left out of the growth tests, so they use one
    fewer quarter.
    """
    quarters = [str(p) for p in pd.period_range("2010Q1", "2012Q4",
                                                freq="Q")]
    rate = np.linspace(0.5, 3.0, len(quarters)) ** 2
    rows = []
    for bank in eda.BANKS:
        nii = 100 + 10 * rate
        if bank == "JPM":
            nii = nii.copy()
            nii[6:] = nii[6:] * 2
        growth = pd.Series(nii).pct_change() * 100
        rows.append(pd.DataFrame({
            "bank": bank, "quarter": quarters, "avg_fedfunds": rate,
            "nii": nii, "nii_growth": growth,
            "excess_return": np.sin(np.arange(len(quarters)))}))
    df = pd.concat(rows, ignore_index=True)
    jumps = analysis.size_jumps(df)
    assert list(jumps["bank"]) == ["JPM"]
    assert list(jumps["quarter"]) == ["2011Q3"]
    result = analysis.rq4(df)
    assert close(result.loc[("BAC", "level"), "r"], 1.0)
    assert result.loc[("BAC", "change"), "n"] == len(quarters) - 1
    assert result.loc[("JPM", "change"), "n"] == len(quarters) - 2


def main():
    test_bonferroni_cutoff()
    test_pearson_arrays()
    test_bootstrap_corr_ci()
    test_permutation_test()
    test_cumulative_return()
    test_rq2()
    test_rq1_and_rq3()
    test_add_rate_change()
    test_rq4_size_jumps()
    print("All analysis tests passed!")


if __name__ == "__main__":
    main()

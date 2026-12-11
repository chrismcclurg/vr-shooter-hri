"""Confirmatory analysis of the robot study (dissertation Tables 5.5-5.7).

    python src/analyze.py

Writes results/outcomes.csv, results/descriptives.csv and results/hypotheses.csv.
"""
import sys

sys.dont_write_bytecode = True      # keep src/ free of __pycache__
import numpy as np
import pandas as pd
from scipy import stats

from outcomes import OUTCOMES, table
from settings import CONDITIONS, ROOT

ROBOT = ["PH", "AL", "AM", "AH"]
# preregistered comparisons i-v: presence, approach, lights, smoke, lights and smoke
COMPARISONS = {"I": (["NR"], ROBOT), "II": (["PH"], ["AH"]), "III": (["AL"], ["AM"]),
               "IV": (["AM"], ["AH"]), "V": (["AL"], ["AH"])}
# families of correlated outcomes, each corrected separately
FAMILIES = {"harm": [(c, v) for v in ("v", "s") for c in ("I", "II", "III", "IV", "V")],
            "attention": [(c, v) for v in ("g", "sr") for c in ("II", "III", "IV", "V")],
            "movement": [(c, "d") for c in ("I", "II", "III", "IV", "V")]}


def welch(a, b):
    test = stats.ttest_ind(a, b, equal_var=False)
    na, nb, va, vb = len(a), len(b), np.var(a, ddof=1), np.var(b, ddof=1)
    df = (va / na + vb / nb) ** 2 / ((va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1))
    pooled = np.sqrt(((na - 1) * va + (nb - 1) * vb) / (na + nb - 2))
    g = (np.mean(b) - np.mean(a)) / pooled * (1 - 3 / (4 * (na + nb) - 9))       # Hedges' g
    return test.statistic, df, test.pvalue, g


def hypotheses(runs):
    rows = []
    for family, tests in FAMILIES.items():
        results = []
        for comparison, outcome in tests:
            first, second = COMPARISONS[comparison]
            a = runs.loc[runs.condition.isin(first), outcome].to_numpy(float)
            b = runs.loc[runs.condition.isin(second), outcome].to_numpy(float)
            t, df, p, g = welch(a, b)
            results.append({"family": family, "comparison": comparison, "outcome": outcome,
                            "from": "+".join(first), "to": "+".join(second), "mean_from": a.mean(),
                            "mean_to": b.mean(), "t": t, "df": df, "p": p, "g": g})
        results.sort(key=lambda r: r["p"])
        running = 0.0
        for k, r in enumerate(results):
            r["p_adj"] = min(r["p"] * (len(results) - k), 1.0)       # as published
            running = max(running, r["p_adj"])
            r["p_holm"] = running                                    # Holm's step-down maximum
        rows += results
    return pd.DataFrame(rows)


def main():
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    runs = table()
    runs.to_csv(out / "outcomes.csv", index=False)
    summary = runs.groupby("condition")[list(OUTCOMES)].agg(["mean", "std"]).loc[CONDITIONS]
    summary.columns = [f"{o}_{s}" for o, s in summary.columns]
    summary.round(3).to_csv(out / "descriptives.csv")
    tests = hypotheses(runs)
    tests.to_csv(out / "hypotheses.csv", index=False)
    print(summary.round(2).T.to_string(), "\n")
    print(tests[["family", "comparison", "outcome", "from", "to", "p", "p_adj", "p_holm", "g"]]
          .round(3).to_string(index=False))


if __name__ == "__main__":
    main()

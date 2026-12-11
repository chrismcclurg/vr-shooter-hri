"""Bar charts of the five outcomes by robot condition (dissertation Figures 5.6-5.10).

    python src/figures.py

Bars are means with 95% confidence intervals. Stars mark unadjusted Welch tests (descriptive only).
"""
import sys

sys.dont_write_bytecode = True      # keep src/ free of __pycache__
from itertools import combinations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from outcomes import OUTCOMES, table
from settings import ROOT

ORDER = ["NR", "AL", "AM", "PH", "AH"]


def draw(runs, outcome, path):
    groups = [runs.loc[runs.condition == c, outcome].to_numpy(float) for c in ORDER]
    means = np.array([g.mean() for g in groups])
    errors = np.array([1.96 * stats.sem(g) for g in groups])
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.bar(ORDER, means, yerr=errors, capsize=4, color="#555555", edgecolor="black")
    top = (means + errors).max()
    level = top * 1.06
    for i, j in combinations(range(len(ORDER)), 2):
        if groups[i].std() == 0 or groups[j].std() == 0:
            continue                                      # no robot: nothing to look or shoot at
        p = stats.ttest_ind(groups[i], groups[j], equal_var=False).pvalue
        if p < 0.05:
            ax.plot([i, i, j, j], [level, level * 1.01, level * 1.01, level], color="black", lw=1)
            ax.text((i + j) / 2, level * 1.01, "*" * sum(p < a for a in (.05, .01, .001)),
                    ha="center", va="bottom")
            level += top * 0.08
    ax.set_ylabel(OUTCOMES[outcome].capitalize())
    ax.set_xlabel("Robot condition")
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def main():
    out = ROOT / "results" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    runs = table()
    for outcome in OUTCOMES:
        draw(runs, outcome, out / f"{outcome}.png")
    print("figures written to", out)


if __name__ == "__main__":
    main()

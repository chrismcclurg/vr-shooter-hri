"""The analysis reproduces the dissertation's confirmatory tables (5.5-5.7)."""
import numpy as np
import pandas as pd
import pytest

from analyze import hypotheses
from outcomes import table
from settings import CONDITIONS, DATA, FOLDERS, ROOT


@pytest.fixture(scope="module")
def runs():
    return table()


def test_thirty_runs_per_condition(runs):
    assert runs.condition.value_counts().to_dict() == {c: 30 for c in CONDITIONS}
    assert not runs.isna().any().any()


def test_matches_published_tables(runs):
    published = pd.read_csv(ROOT / "config" / "published.csv")
    merged = published.merge(hypotheses(runs), on=["comparison", "outcome"], suffixes=("_pub", ""),
                             validate="one_to_one")
    assert len(merged) == len(published)
    for column in ("p", "p_adj"):
        np.testing.assert_allclose(merged[column], merged[f"{column}_pub"], atol=6e-4)
    np.testing.assert_allclose(merged.g.abs(), merged.g_pub, atol=6e-3)


def test_data_has_no_dates_or_names():
    paths = [p for c in CONDITIONS for p in (DATA / "trajectories" / FOLDERS[c]).glob("P00/*.csv")]
    assert paths
    for path in paths:
        header = path.open().readline().strip().split(",")
        assert not {"date", "time", "name", "participant"} & set(header), path

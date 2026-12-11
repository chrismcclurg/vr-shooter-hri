"""The five behavioural outcomes of each run (dissertation 5.3.2), from data/runs/."""
import numpy as np
import pandas as pd

from settings import CFG, CONDITIONS, ROOT

OUTCOMES = {"v": "victims", "s": "shots at people", "d": "distance (m)",
            "g": "gaze at robot (%)", "sr": "shots at robot (%)"}


def run_outcomes(folder):
    shooter = pd.read_csv(folder / "shooter.csv")
    people = pd.read_csv(folder / "npcs.csv")
    xy = shooter[["x", "y"]].to_numpy()
    last = shooter.iloc[-1]
    last_step = people[people["step"] == shooter["step"].iloc[-1]]
    return {
        "v": int((last_step["alive"] == 0).sum()),
        "s": int(last["gun_shots"] - last["shots_at_robot"]),
        "d": np.round(np.linalg.norm(np.diff(xy, axis=0), axis=1).sum() * CFG["metres_per_unit"], 1),
        "g": 100 * (shooter["eye_object"] == "robot").mean(),
        "sr": 100 * last["shots_at_robot"] / last["gun_shots"],
    }


def table():
    """One row per run: condition, run and the outcomes."""
    rows = [{"condition": c, "run": f.name, **run_outcomes(f)}
            for c in CONDITIONS for f in sorted((ROOT / "data" / "runs" / c).glob("P*"))]
    return pd.DataFrame(rows)

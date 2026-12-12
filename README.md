# vr-shooter-hri

Can a robot disrupt a school shooter? Analysis of the virtual-reality robot study (dissertation
Chapter 5; IJCAI-26): 150 participants, five robot conditions, plus a live server that predicts the
shooter's path for the robot in the Unity simulation ([shootersim](https://github.com/chrismcclurg/shootersim)).

## Setup

Needs Python 3.12. From the repository root, in Git Bash:

```bash
python -m venv .venv
source .venv/Scripts/activate            # PowerShell: .\.venv\Scripts\Activate.ps1   Linux: .venv/bin/activate
python -m pip install --upgrade pip      # pip 25.1+ is needed for --group
pip install --group all --extra-index-url https://download.pytorch.org/whl/cu121
```

Dependencies are listed in `pyproject.toml`. The server and the analysis run on a CPU, so
`--extra-index-url` can be left off on a machine without an NVIDIA GPU.

## Data

The data is in [vr-shooter-data](https://github.com/chrismcclurg/vr-shooter-data). Clone it next to
this repository:

```bash
git clone https://github.com/chrismcclurg/vr-shooter-data ../vr-shooter-data
```

To keep it somewhere else, set `VR_SHOOTER_DATA` to its `data/` folder.

The analysis reads the `2024_no-robot` (condition `NR`) and `2024_robot-*` trajectories, and measures
distance on the moving-average positions. The server reads the Columbine maps.

## Running

With the environment activated:

```bash
bash scripts/run.sh                      # tests, behavioural results and figures
python src/server.py                     # live prediction for the Unity simulation
ruff check                               # lint (rules in pyproject.toml)
```

## Results

| | no robot | aggressive + low | aggressive + medium | passive + high | aggressive + high |
|---|---|---|---|---|---|
| Victims | 35.2 | 32.1 | 29.2 | 24.8 | 18.8 |
| Shots at people | 97.8 | 104.4 | 115.8 | 88.4 | 77.6 |
| Distance (m) | 261 | 276 | 261 | 287 | 272 |
| Gaze at robot (%) | 0 | 9.6 | 12.9 | 3.5 | 10.1 |
| Shots at robot (%) | 0 | 7.3 | 11.6 | 9.6 | 9.8 |

The confirmatory tests (Tables 5.5-5.7) reproduce. Survey and demographic results (Tables 5.8-5.11)
depend on participant answers that are not shared.

## The live server

The server used during the study was not recovered, so `src/server.py` is a rewrite. It reads the
messages of `ShooterPredictor.cs` and predicts with the RO-LSTM of
[vr-shooter-lstm](https://github.com/chrismcclurg/vr-shooter-lstm) (5 s ahead, mean of the five
cross-validation folds). It should not be taken as the code participants experienced.

## Notes on the dissertation text

- "Shots" counts shots at people; shots at the robot are reported separately.
- Adjusted p-values (`p_adj`) follow the published calculation. `p_holm` adds Holm's step-down
  maximum; no conclusion changes.
- Distances treat one map unit as one foot.

## Layout

| Folder | Contents |
|---|---|
| `src/` | the code: one flat set of modules |
| `config/` | conditions, settings and the published values |
| `weights/` | RO-LSTM weights for the server (not in git) |
| `results/` | analysis output (not in git) |
| `tests/` | tests |
| `scripts/` | `run.sh`: tests and results |

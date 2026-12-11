# src/

Flat modules, run from the repository root (`python src/<name>.py`).

| Module | Role |
|---|---|
| `settings.py` | paths and configuration |
| `outcomes.py` | the five behavioural outcomes of each run |
| `analyze.py` | descriptives and confirmatory tests (Tables 5.5-5.7) |
| `figures.py` | bar charts by condition (Figures 5.6-5.10) |
| `logs.py` | the Unity message format and coordinate transform |
| `predictor.py` | RO-LSTM and its inputs, one message at a time |
| `server.py` | UDP server for the simulation |

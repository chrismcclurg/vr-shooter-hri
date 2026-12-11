"""Paths and configuration shared by all modules."""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load((ROOT / "config" / "experiment.yaml").read_text())
CONDITIONS = list(CFG["conditions"])

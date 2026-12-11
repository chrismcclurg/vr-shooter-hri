"""Message format, coordinates and prediction. Uses untrained networks, so no weights are needed."""
import numpy as np
import pytest
import torch

import logs
from predictor import RO, Predictor
from server import respond


def message(t_total, x, t_shoot=1.0, ahead=5, people=3):
    xyz = ",".join(f"{600 + i},42,{600 + i}" for i in range(people))
    flags = ",".join("1" for _ in range(people))
    player = f"{x},42,600,0,90,0,0,0,0,0,wall,1,2,3,3.1,3.2"
    return ";".join([f"{t_total},{t_shoot},{ahead}", player, f"{xyz},{flags},{flags},",
                     "1," * 17, "0," * 90, "1,1,0,0,0,0,0,0"])


@pytest.fixture
def predictor():
    torch.manual_seed(0)
    return Predictor({10: [RO(10).eval()]})


def test_coordinates_round_trip():
    x, y, z = 650.0, 42.0, 700.0
    back = logs.to_unity(*logs.to_map(x, y, z))
    np.testing.assert_allclose(back, (x, y, z), atol=0.5)


def test_parse():
    m = logs.parse(message(12.5, 700, people=4))
    assert m["ahead"] == 5 and m["people"].shape == (4, 5)
    assert len(m["open_visible"]) == 17 and len(m["closed_visible"]) == 90


def test_reply_has_the_form_unity_reads(predictor):
    for i in range(14):                      # first the short-history fallback, then the network
        parts = respond(predictor, message(i * 0.5, 600 + i)).split(";")
        assert len(parts) == 4
        assert all(len(p.split(",")) == 10 and np.isfinite([float(v) for v in p.split(",")]).all()
                   for p in parts[1:])


def test_fallback_continues_the_recent_velocity(predictor):
    for i in range(5):
        path = predictor.handle(logs.parse(message(i * 0.5, 600 + 3 * i)))
    steps = np.diff(path, axis=0)
    assert np.allclose(steps, steps[0]) and np.linalg.norm(steps[0]) > 0


def test_nothing_is_remembered_before_shooting(predictor):
    path = predictor.handle(logs.parse(message(1.0, 650, t_shoot=0)))
    assert len(predictor.history) == 0 and np.allclose(path, path[0])

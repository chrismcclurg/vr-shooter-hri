"""Online shooter-path prediction with the RO-LSTM of vr-shooter-lstm (dissertation Chapter 4).

The network and its inputs are copied from that repository so this one runs on its own. Everything at
time t uses messages up to t.
"""
from collections import deque

import numpy as np
import pandas as pd
import torch
from torch import nn

from logs import to_map
from settings import CFG, DATA, ROOT

CELL, CROP, POLAR, POLAR_RADIUS = 3.0, 21, 20, 100.0
HORIZONS = (10, 20, 40)                     # time steps: 5, 10, 20 s


class LSTM(nn.Module):
    def __init__(self, inputs, hidden):
        super().__init__()
        self.cell = nn.LSTM(inputs, hidden, batch_first=True)    # name matches the saved weights

    def forward(self, x, state=None):
        out, (h, c) = self.cell(x, None if state is None else (state[0][None], state[1][None]))
        return out, (h[0], c[0])


class RO(nn.Module):
    """Six encoders (velocity, walls, open and closed doors, living and dead people), one decoder."""

    def __init__(self, horizon):
        super().__init__()
        self.horizon = horizon
        self.encoders = nn.ModuleList([LSTM(n, 64) for n in (2, 441, 400, 400, 400, 400)])
        self.bn_h, self.bn_c = nn.BatchNorm1d(384, eps=1e-3), nn.BatchNorm1d(384, eps=1e-3)
        self.proj_h, self.proj_c = nn.Linear(384, 256), nn.Linear(384, 256)
        self.decoder = LSTM(256, 256)
        self.out = nn.Linear(256, 2)

    def forward(self, *streams):
        states = [e(x)[1] for e, x in zip(self.encoders, streams)]
        h = torch.tanh(self.proj_h(self.bn_h(torch.cat([s[0] for s in states], 1))))
        c = torch.tanh(self.proj_c(self.bn_c(torch.cat([s[1] for s in states], 1))))
        return self.out(self.decoder(h[:, None].expand(-1, self.horizon, -1), (h, c))[0])


def load_models(folder=ROOT / "weights" / "ro"):
    """{horizon: [one network per cross-validation fold]}"""
    models = {}
    for horizon in HORIZONS:
        for path in sorted(folder.glob(f"S*_{horizon // 2:02d}s.pt")):
            net = RO(horizon)
            net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
            models.setdefault(horizon, []).append(net.eval())
    if not models:
        raise FileNotFoundError(f"no RO-LSTM weights in {folder} (see weights/README.md)")
    return models


def floor_of(height):
    return np.where(np.asarray(height) < 10, 1, 2)


def load_walls():
    """(2, H, W) uint8, one wall grid per floor."""
    return np.stack([(pd.read_csv(DATA / "maps" / "columbine" / f"map{i}.csv", header=None)
                      .fillna(0).to_numpy().astype(int) == 1).astype(np.uint8) for i in (1, 2)])


def load_doors():
    """{'open': (n, 3), 'closed': (n, 3)} door positions in map coordinates, in the order Unity
    reports them."""
    table = pd.read_csv(DATA / "maps" / "columbine" / "doors.csv")
    return {kind: np.column_stack(to_map(t.x.to_numpy(), t.y.to_numpy(), t.z.to_numpy()))
            for kind, t in table.groupby("kind", sort=False)}


def wall_crop(walls, pos):
    """The CROP x CROP wall cells around the shooter; empty outside the map."""
    xi, yi = (int(np.floor(v / CELL + 0.5)) for v in pos[:2])
    grid = walls[int(floor_of(pos[2])) - 1]
    padded = np.zeros((CROP, CROP), np.int8)
    top, left = yi - CROP // 2, xi - CROP // 2
    r0, r1 = max(top, 0), min(top + CROP, grid.shape[0])
    c0, c1 = max(left, 0), min(left + CROP, grid.shape[1])
    if r0 < r1 and c0 < c1:
        padded[r0 - top:r1 - top, c0 - left:c1 - left] = grid[r0:r1, c0:c1]
    return padded.ravel()


def polar_grid(points, pos):
    """(400,) occupancy of the (n, 3) points on the shooter's floor, by distance and angle."""
    out = np.zeros((POLAR, POLAR), np.int8)
    if len(points):
        points = points[floor_of(points[:, 2]) == floor_of(pos[2])]
        dx, dy = points[:, 0] - pos[0], points[:, 1] - pos[1]
        r = np.hypot(dx, dy)
        theta = np.mod(np.arctan2(dy, dx), 2 * np.pi)
        near = r < POLAR_RADIUS
        out[np.minimum((r[near] // (POLAR_RADIUS / POLAR)).astype(int), POLAR - 1),
            np.minimum((theta[near] // (2 * np.pi / POLAR)).astype(int), POLAR - 1)] = 1
    return out.ravel()


class Predictor:
    """Feed it parsed messages (logs.parse); it returns the predicted path in map coordinates."""

    def __init__(self, models=None):
        self.models = load_models() if models is None else models
        self.walls, self.doors = load_walls(), load_doors()
        self.history = deque(maxlen=max(HORIZONS))         # one tuple of six features per step
        self.last = None                                   # (time, position)

    def update(self, message):
        pos, t = message["pos"], message["t_total"]
        velocity = np.zeros(2)
        if self.last is not None and t > self.last[0]:
            velocity = (pos[:2] - self.last[1][:2]) / (t - self.last[0])
        self.last = (t, pos)
        people = message["people"]                         # x, y, height, alive, visible
        self.history.append((
            velocity.astype(np.float32), wall_crop(self.walls, pos),
            polar_grid(self.doors["open"], pos), polar_grid(self.doors["closed"], pos),
            polar_grid(people[people[:, 3] == 1][:, :3], pos),
            polar_grid(people[people[:, 3] == 0][:, :3], pos)))

    @torch.no_grad()
    def predict(self, seconds):
        """(2 * seconds, 2) future positions. Until enough history exists for the network, the
        shooter is assumed to keep their recent average velocity."""
        dt = CFG["dt"]
        horizon = max(1, int(round(seconds / dt)))
        here = self.last[1][:2]
        usable = [h for h in self.models if h >= horizon and len(self.history) >= h]
        if not usable:
            recent = [step[0] for step in list(self.history)[-10:]]
            velocity = np.tile(np.mean(recent, axis=0), (horizon, 1))
        else:
            h = min(usable)
            streams = [torch.from_numpy(np.stack(s).astype(np.float32))[None]
                       for s in zip(*list(self.history)[-h:])]
            velocity = np.mean([net(*streams)[0].numpy() for net in self.models[h]], axis=0)[:horizon]
        return here + np.cumsum(velocity, axis=0) * dt

    def handle(self, message):
        """One parsed message -> predicted path. Before shooting starts, nothing is remembered and
        the path stays at the current position."""
        if message["t_shoot"] <= 0:
            self.history.clear()
            self.last = None
            return np.tile(message["pos"][:2], (2 * message["ahead"], 1))
        self.update(message)
        return self.predict(message["ahead"])

"""The message Unity sends twice a second (ShooterPredictor.cs), also saved as the raw study logs.

time;player;people;open doors;closed doors;robots
  time    total, since shooting started, seconds ahead to predict
  player  x,y,z, rot x,y,z, shots, reloads, dry fires, robot hits, gaze object, gaze x,y,z, eye diameters
  people  all x,y,z, then all `visible` flags, then all `alive` flags
  doors   one `visible` flag per door
  robots  two `sees the shooter` flags, then two x,y,z
Positions are Unity coordinates (y is height).
"""
import numpy as np

ANGLE = np.radians(35.5)
ORIGIN = (240.0, 70.0)


def to_map(x, y, z):
    """Unity coordinates -> map coordinates (x, y, height)."""
    x1, y1, height = np.round((1620 - z) / 3, 1), np.round(x / 3, 1), np.round(y / 3, 1)
    dx, dy = x1 - ORIGIN[0], y1 - ORIGIN[1]
    return (np.round(dx * np.cos(ANGLE) + dy * np.sin(ANGLE), 1),
            np.round(-dx * np.sin(ANGLE) + dy * np.cos(ANGLE), 1), height)


def to_unity(x, y, height):
    """Map coordinates -> Unity coordinates."""
    x1 = x * np.cos(ANGLE) - y * np.sin(ANGLE) + ORIGIN[0]
    y1 = x * np.sin(ANGLE) + y * np.cos(ANGLE) + ORIGIN[1]
    return np.round(y1 * 3, 1), np.round(height * 3, 1), np.round(1620 - x1 * 3, 1)


def _numbers(text):
    return np.array([float(v) for v in text.split(",") if v], float)


def parse(message):
    """Message string -> dict, positions converted to map coordinates."""
    time, player, people, open_doors, closed_doors = message.split(";")[:5]
    total, shooting, ahead = _numbers(time)
    fields = player.split(",")
    people = _numbers(people)
    n = len(people) // 5
    xyz = people[:3 * n].reshape(n, 3)
    return {
        "t_total": total, "t_shoot": shooting, "ahead": int(ahead),
        "pos": np.array(to_map(*map(float, fields[:3]))),
        "people": np.column_stack([*to_map(*xyz.T), people[4 * n:], people[3 * n:4 * n]]),
        "open_visible": _numbers(open_doors).astype(int),
        "closed_visible": _numbers(closed_doors).astype(int),
    }


def reply(t_total, path, height):
    """Predicted (n, 2) map path -> the string Unity expects: t;x,..;y,..;z,.."""
    x, y, z = to_unity(path[:, 0], path[:, 1], np.full(len(path), height))
    return ";".join([f"{t_total:g}"] + [",".join(f"{v:.1f}" for v in axis) for axis in (x, y, z)])

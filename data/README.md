# data/

| Path | Contents |
|---|---|
| `runs/<condition>/P00..P29/` | the 150 study runs, 2 entries per second, one value per cell. No names, dates or clock times |
| `maps/` | school wall grids (cells 3 units wide) and door positions (Unity coordinates), used by the server |

| File in each run | Columns |
|---|---|
| `shooter.csv` | `step`, `t` (s since shooting began), position `x, y, z` (z is height), `rot_*`, gaze point `eye_*`, pupil diameters, `eye_object`, cumulative `gun_shots, gun_reloads, gun_dryfires, shots_at_robot` |
| `npcs.csv` | one row per person per step: `x, y, z, alive, visible` |
| `doors.csv` | one row per door per step: `x, y, z, open, visible` |
| `robots.csv` | one row per robot per step: `x, y, z, visible, in_fovea, in_central_view` (absent without a robot) |

Conditions: `NR` no robot; `AL`, `AM`, `AH` aggressive approach with low, medium, high distraction;
`PH` passive approach with high distraction. Positions are in map units.

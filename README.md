# VC-Theory-Inspired Hypothesis Assessment

Code for the experiments and figures in the report. It fits six "maps of the Earth" (flat, 3D, 4D, 5D, sphere, cylinder) to real flight times and tests which one is a transformative hypothesis.

## Files

- `assess.py`: all experiments, tables and figures
- `out/figure_data.json`: fitted maps and predictions of the first split, used for the figures

## Setup

Tested with Python 3.13.

```bash
pip install numpy scipy numba matplotlib
curl -LO https://raw.githubusercontent.com/Jonty/airline-route-data/ff16a07/airline_routes.json
```

## Run

```bash
python assess.py airline_routes.json quick --quick   # quick check that it runs (not the report's numbers)
python assess.py airline_routes.json out             # full run, a little over an hour on 2 CPU cores
python assess.py --plots out                         # redraw from out/results.json and out/figure_data.json
```

The full run prints the tables and writes `results.json`, `figure_data.json`, `maps.json` and the figures to `out/`.

## Data

Flight times come from [Jonty/airline-route-data](https://github.com/Jonty/airline-route-data) (commit `ff16a07`). I keep routes that are listed in both directions, and airports with at least 15 such routes, of which at least 6 are longer than 7 hours. This gives 128 airports and 3,127 routes.

## Note

The script also has a wind analysis and three extra figures that are not in the report. The code was written with Claude Code.

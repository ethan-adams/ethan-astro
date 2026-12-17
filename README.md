# ethan-astro

My personal astronomy exploration: looking for new things in public telescope data, and
learning to do it the way a professional astronomer would.

The rules are in `VISION.md`: reproduce known answers before trusting a method, measure
every detector's hit rate with planted fakes, control false alarms, and check every claim
against a second dataset before calling it new.

## Projects

| Folder | What | Status |
|---|---|---|
| `gaia/` | Hidden companions of stars from Gaia DR4 epoch astrometry | method passed its gate; lanes probed |
| `roman/` | Exhaustive search of the Roman Space Telescope first-light images | catalogue pipeline being built |

Each project folder has its own README, scripts, results and tests. Raw data lives in
`data/` and in each project's `data/`, and is not in the repo.

## Setup

    uv sync
    uv run pytest

# Gaia: hidden companions from epoch astrometry

Looking for new things in Gaia DR4. Rigor rules live in `../VISION.md`.
Run scripts from this folder.

## Layout
- `parallax/`: library code (archive access, fitting)
- `scripts/`: runnable analyses; every number in docs comes from one of these
- `figures/`: plots, with `figures/CAPTIONS.md` saying what to notice
- `docs/research/`: landscape and lane choice
- `docs/methods/`: how each method works, with sources
- `docs/learn/`: the astronomy curriculum, visual first
- `docs/log/`: dated lab notebook

## Setup
    uv sync
    uv run pytest

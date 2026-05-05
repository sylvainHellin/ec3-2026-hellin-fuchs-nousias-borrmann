# Analysis Scripts

Statistical analysis and figure generation for the BIM-QA evaluation paper.

## Requirements

- Python 3.13+
- [uv](https://docs.astral.sh/uv/) (package manager)

## Usage

```bash
# Install dependencies (handled automatically by uv run)
uv run regenerate_figures.py   # Rebuild figures from CSV data
uv run main.py                 # Full statistical analysis pipeline
```

`uv run` resolves dependencies from `pyproject.toml` and `uv.lock` automatically; no manual venv activation needed.

## Scripts

- `regenerate_figures.py` -- reconstructs `krippendorff_heatmap.png`, `cross_system_comparison.png`, and `agreement_bars.png` from the pre-computed CSV files in `../data/computed/`. This is the primary entry point for reproducing paper figures.
- `main.py` -- original analysis pipeline that computes statistics and generates additional diagnostic figures from raw evaluation data. Expects `../results.csv` (a combined long-format file not included here; use the per-evaluator ratings in `../data/ratings/` as the source of truth).

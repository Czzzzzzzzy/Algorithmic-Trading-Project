# BUSI70575 Coursework Package

This folder contains the two final coursework CSV files and the code used to build them.

## Main Files

- `metamodel_predictions.csv`: required metamodel probabilities, with columns `date,instrument,prediction`.
- `strategy_weights.csv`: optional strategy weights, with columns `date,instrument,weight`.

## Notebook Workflow

Open and run:

`code/coursework/notebooks/00_coursework_pipeline.ipynb`

The notebook runs the workflow from the input data to the final CSV files:

1. Load `ohlcv_data.csv` and `primary_signals.csv`.
2. Run the metamodel pipeline for the 2022H1 prediction window.
3. Write `metamodel_predictions.csv`.
4. Run the optional neural portfolio strategy.
5. Write `strategy_weights.csv`.

Each section shows a small summary table or preview of the output it creates.

## Dependencies

Use Python 3 with the packages listed in `code/requirements.txt`:

`numpy pandas scipy scikit-learn torch jupyter`

## Running from the Command Line

The notebook is the clearest entry point. The same core workflow can also be run from this package root:

```bash
cd code
python - <<'PY'
from dataclasses import replace
from pathlib import Path

from coursework.src.config import CONFIG
from coursework.src.pipeline import run_coursework_pipeline
from coursework.src.neural_portfolio import run_neural_portfolio_strategy

config = replace(
    CONFIG,
    ohlcv_path=Path("ohlcv_data.csv"),
    primary_signals_path=Path("primary_signals.csv"),
    output_dir=Path("outputs"),
    prediction_start="2022-01-01",
    prediction_end="2022-06-30",
)

metamodel = run_coursework_pipeline(config)
strategy = run_neural_portfolio_strategy(config)

print("metamodel:", metamodel.prediction_path)
print("strategy:", strategy["strategy_weights_path"])
PY
```

For another official evaluation period, change the input filenames and prediction dates in the final notebook section.

# Reproduction Guide

This package contains only the coursework deliverables and the code needed to reproduce them.

## Deliverable Files

- `metamodel_predictions.csv`: required metamodel probabilities, with columns `date,instrument,prediction`.
- `strategy_weights.csv`: optional strategy weights, with columns `date,instrument,weight`.

## Code Entry Point

The readable entry point is:

`code/coursework/notebooks/00_final_reproducible_pipeline.ipynb`

The notebook calls the reusable Python modules in `code/coursework/src/`.

## Dependencies

Use Python 3 with:

`numpy pandas scipy scikit-learn torch`

## Command-Line Reproduction

From this package root:

```bash
cd code
python - <<'PY'
from dataclasses import replace
from pathlib import Path
import shutil

from coursework.src.config import CONFIG
from coursework.src.pipeline import run_coursework_pipeline
from coursework.src.neural_portfolio import run_neural_portfolio_strategy
from coursework.src.prediction import predict_new_period

config = replace(
    CONFIG,
    ohlcv_path=Path("ohlcv_data.csv"),
    primary_signals_path=Path("primary_signals.csv"),
    output_dir=Path("outputs"),
    prediction_start="2022-01-01",
    prediction_end="2022-06-30",
)

config.output_dir.mkdir(parents=True, exist_ok=True)
shutil.copy2(Path("../metamodel_predictions.csv"), config.final_prediction_path)

metamodel = run_coursework_pipeline(config)
strategy = run_neural_portfolio_strategy(config)

shutil.copy2(metamodel.prediction_path, Path("../metamodel_predictions_reproduced.csv"))
shutil.copy2(
    strategy["strategy_weights_path"],
    Path("../strategy_weights_reproduced.csv"),
)

print("metamodel:", metamodel.prediction_path)
print("strategy:", strategy["strategy_weights_path"])
PY
```

The reproduced files are written as:

- `metamodel_predictions_reproduced.csv`
- `strategy_weights_reproduced.csv`

They can be compared with the submitted `metamodel_predictions.csv` and `strategy_weights.csv`.

## Hidden Period Rerun

For another period, place the extended official input files in `code/`, then change only:

```python
hidden_config = replace(
    CONFIG,
    ohlcv_path=Path("ohlcv_data_extended.csv"),
    primary_signals_path=Path("primary_signals_extended.csv"),
    output_dir=Path("outputs_hidden"),
    prediction_start="2022-07-01",
    prediction_end="2022-12-31",
)
predict_new_period(hidden_config, output_path=hidden_config.final_prediction_path)
run_neural_portfolio_strategy(hidden_config)
```

The code uses only information available before each prediction date.

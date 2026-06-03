# BUSI70575 Coursework Package

This folder contains the two final coursework CSV files and the code used to build them.

## Main Files

- `metamodel_predictions.csv`: required metamodel probabilities, with columns `date,instrument,prediction`.
- `strategy_weights.csv`: optional strategy weights, with columns `date,instrument,weight`.

## End-to-End Notebook Run

Open and run all cells in:

`code/coursework/notebooks/00_coursework_pipeline.ipynb`

The notebook starts from `ohlcv_data.csv` and `primary_signals.csv`, runs the full coursework workflow end-to-end, and writes the final CSV files plus the supporting research summaries:

1. Load `ohlcv_data.csv` and `primary_signals.csv`.
2. Build the feature matrix and save the intermediate feature CSV files.
3. Apply triple-barrier labels.
4. Train and compare the required model families.
5. Compute correlated-cluster feature importance.
6. Evaluate the selected metamodel against the blind primary-signal baseline.
7. Write `metamodel_predictions.csv`.
8. Run the optional neural portfolio strategy and write `strategy_weights.csv`.

The project modules under `code/coursework/src/` contain the implementation details. The notebook is the single visible entry point for running the submission.

The main output folder is `code/outputs/`. Useful files include:

- `00_coursework_marking_map.csv`: maps each marking-scheme section to the files produced by the pipeline.
- `00_end_to_end_pipeline_summary.md`: short run summary, selected model, and main deliverables.
- `00_output_manifest.csv`: row counts, date ranges, and SHA256 hashes for the main files.
- `01_feature_inventory.csv`: per-feature purpose and whether the final Logistic/MLP blend uses it.
- `02_triple_barrier_summary.csv`: barrier settings, label counts, and labeling diagnostics.
- `03_ranked_model_candidates.csv`: model/feature candidates ranked by public-window AUC.
- `04_cluster_importance_summary.csv`: correlated-cluster MDA summary.
- `05_model_evaluation_by_instrument.csv`: per-instrument OOS metrics against the blind baseline.
- `06_strategy_backtest_selected.csv`: optional strategy metrics, including CAGR, volatility, Sharpe, Sortino, drawdown, holding period, and turnover.

The notebook also creates a smaller marking-scheme package:

```text
code/required_coursework_outputs/
```

That package separates the directly requested coursework evidence into folders for feature engineering, triple-barrier labeling, model comparison, cluster importance, model evaluation, and the optional strategy bonus.

## Feature Design

The workflow writes two intermediate feature files in the output folder:

- `code/outputs/engineered_feature_matrix.csv`: lagged market and signal variables before meta-labels are attached.
- `code/outputs/labeled_feature_matrix.csv`: the same modelling panel after triple-barrier labels and signal-history features are added.

The first file is cached with a small metadata file. If the OHLCV file, primary-signal file, seed, or HMM setting changes, the cache is rebuilt automatically. For the same inputs, later runs can reuse the saved feature matrix instead of recomputing the OHLCV-derived variables.

The feature blocks are documented in `01_feature_engineering_summary.csv` and `01_feature_inventory.csv`. In short:

- baseline market features: lagged returns, momentum, volatility, RSI/MACD, volume/open-interest, cross-sectional ranks, and GMM/PCA regime state.
- HMM latent-state features: filtered hidden-state probabilities, entropy, state id, state persistence, and state-change probability.
- side-adjusted features: returns and technical indicators multiplied by the primary-signal direction, so the model can learn whether the market is moving with or against the signal.
- signal-history features: recent hit rates, average signal return, long/short win rates, and recent success/failure streaks.
- volatility, trend, and regime context: stress percentiles, drawdowns, trend t-statistics, and regime-by-signal interactions.

The final blend uses two feature views rather than one large feature set: Logistic Regression uses the simpler baseline market features, while the MLP uses side-adjusted and signal-history features.

## Model Choice

The metamodel is selected after trying the main model types requested in the coursework brief: a linear model, several tree/boosting models, and a neural network. The notebook runs this comparison and shows the validation and public-window summaries before writing the final prediction file.

The final prediction file uses a 50/50 blend of Logistic Regression and a signal-history MLP. The two parts deliberately use different feature views: Logistic Regression uses the simpler baseline feature set as a stable anchor, while the MLP uses the signal-history features that describe recent primary-signal performance. The notebook includes this blend in the comparison table alongside the single-model candidates. Some boosting models look better on validation, but their public-window ranking performance is weaker, so they are useful reference points rather than the final choice.

The final model should be read as a modest metamodel improvement, mainly in ranking ability. The blind primary-signal baseline can have a high F1 because it accepts almost every non-zero signal, but it has no useful ranking power. For this task, ROC AUC is the cleaner way to see whether the metamodel is learning when a primary signal is more or less worth following.

## Testing on New 2022H2 Data

If the official 2022H2 files are supplied, place them in the `code/` folder, for example:

```text
code/ohlcv_data_extended.csv
code/primary_signals_extended.csv
```

Then open the notebook and go to the final section, `Running on Another Evaluation Window`. Set `RUN_NEW_PERIOD_EXAMPLE = True` and keep or adjust:

```python
ohlcv_path=CODE_ROOT / "ohlcv_data_extended.csv"
primary_signals_path=CODE_ROOT / "primary_signals_extended.csv"
prediction_start="2022-07-01"
prediction_end="2022-12-31"
output_dir=CODE_ROOT / "outputs_new_period"
```

That section trains only on information available before the new prediction window, writes the new metamodel probabilities to the new output folder, and then builds the optional strategy weights from those probabilities. The original 2022H1 submission CSVs are not needed for this new-period run.

The new-period output folder will also contain:

```text
outputs_new_period/engineered_feature_matrix.csv
outputs_new_period/labeled_feature_matrix.csv
```

These files are the easiest way to check that the 2022H2 variables were constructed from the new input data. The notebook sets `rebuild_feature_cache=True` in the new-period example so the feature files are rebuilt when those extended inputs are first used.

## Dependencies

Use Python 3 with the packages listed in `code/requirements.txt`:

`numpy pandas scipy scikit-learn torch jupyter`

## Python-Level Entry Point

The notebook is the intended entry point. If you need a Python-level call, the same core workflow is:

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
strategy = run_neural_portfolio_strategy(config, predictions=metamodel.final_predictions)

print("metamodel:", metamodel.prediction_path)
print("strategy:", strategy["strategy_weights_path"])
PY
```

For another official evaluation period, use the final notebook section and change the input filenames and prediction dates as described above.

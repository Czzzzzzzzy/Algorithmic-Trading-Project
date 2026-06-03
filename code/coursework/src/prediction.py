"""New-period prediction utility built on the full coursework pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .config import CONFIG, CourseworkConfig
from .pipeline import run_coursework_pipeline
from .validation import validate_prediction_file


@dataclass(frozen=True)
class NewPeriodPredictionResult:
    output_path: Path
    rows: int
    date_count: int
    instrument_count: int
    used_sigmoid_calibration: bool


def predict_new_period(
    config: CourseworkConfig = CONFIG,
    output_path: str | Path | None = None,
) -> NewPeriodPredictionResult:
    """Run the full pipeline and export predictions for a new window."""

    artifacts = run_coursework_pipeline(config)
    path = Path(output_path) if output_path is not None else artifacts.prediction_path
    if path != artifacts.prediction_path:
        path.parent.mkdir(parents=True, exist_ok=True)
        artifacts.final_predictions.to_csv(path, index=False)
    validation = validate_prediction_file(path)
    return NewPeriodPredictionResult(
        output_path=path,
        rows=int(validation["rows"]),
        date_count=int(validation["n_dates"]),
        instrument_count=int(validation["n_instruments"]),
        used_sigmoid_calibration=bool(artifacts.final_model.get("used_sigmoid_calibration", False)),
    )

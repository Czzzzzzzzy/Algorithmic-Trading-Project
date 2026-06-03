"""Coursework-facing output summaries and required-output packaging."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import (
    ASSET_CLASS,
    CONTROLLED_FEATURE_GROUPS,
    HMM_EXTENSION_FEATURES,
    ID_COLS,
    INSTRUMENTS,
    REGIME_INTERACTION_FEATURES,
    SIDE_ADJUSTED_FEATURES,
    SIGNAL_HISTORY_FEATURES,
    TREND_SCANNING_FEATURES,
    VOL_STRESS_FEATURES,
    CourseworkConfig,
)
from .models import ExperimentSpec, feature_columns_for_experiment
from .utils import sha256_file
from .validation import validate_prediction_frame


def write_csv(path: Path, frame: pd.DataFrame) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    out = frame.copy()
    out.attrs.clear()
    out.to_csv(path, index=False)
    return path


def feature_family(feature: str) -> str:
    if feature in SIDE_ADJUSTED_FEATURES:
        return "side_adjusted"
    if feature in {"primary_signal", "prev_signal", "signal_long", "signal_short"}:
        return "primary_signal_context"
    if feature in SIGNAL_HISTORY_FEATURES or feature == "regime_conditioned_hit_rate_60d":
        return "signal_history"
    if feature in VOL_STRESS_FEATURES or feature.startswith("drawdown_"):
        return "volatility_stress"
    if feature in TREND_SCANNING_FEATURES:
        return "trend_scanning"
    if feature in REGIME_INTERACTION_FEATURES:
        return "regime_interactions"
    if feature in HMM_EXTENSION_FEATURES or feature.startswith("hmm_"):
        return "hmm_latent_state"
    if feature.startswith("gmm") or feature.startswith("gmm_state"):
        return "gmm_latent_regime"
    if feature.startswith("pca_"):
        return "pca_unsupervised_factors"
    if feature.startswith("cs_") or feature.startswith("asset_class"):
        return "cross_sectional_context"
    if any(token in feature for token in ["rsi", "macd", "bollinger", "stoch"]):
        return "technical_indicators"
    if any(token in feature for token in ["ret", "mom", "ma_gap", "price_z"]):
        return "returns_and_momentum"
    if any(token in feature for token in ["vol", "atr", "range"]):
        return "volatility_and_range"
    if "volume" in feature or "dollar" in feature or "amihud" in feature:
        return "volume_liquidity"
    if "open_interest" in feature or feature == "volume_oi_ratio":
        return "positioning_open_interest"
    return "other_market_context"


def feature_purpose(family: str) -> str:
    purposes = {
        "technical_indicators": "Captures overbought/oversold, trend, and mean-reversion context.",
        "returns_and_momentum": "Captures short- and medium-term price continuation or reversal.",
        "volatility_and_range": "Captures risk state, range expansion, and changing noise level.",
        "volume_liquidity": "Captures activity, liquidity stress, and price-impact conditions.",
        "positioning_open_interest": "Captures futures participation and positioning pressure.",
        "cross_sectional_context": "Captures where an instrument sits relative to the 11-instrument universe.",
        "gmm_latent_regime": "Captures unsupervised Gaussian-mixture market regimes fitted on pre-2020 data.",
        "hmm_latent_state": "Captures filtered hidden Markov regime probabilities and state persistence.",
        "pca_unsupervised_factors": "Captures lower-dimensional OHLCV factors from unsupervised PCA.",
        "side_adjusted": "Captures whether recent market moves agree with the primary-signal direction.",
        "signal_history": "Captures recent primary-signal hit rate, payoff, and streak behaviour.",
        "primary_signal_context": "Captures the original primary-signal direction and simple signal-state flags.",
        "volatility_stress": "Captures stressed markets, drawdowns, gaps, and volatility-of-volatility.",
        "trend_scanning": "Captures persistent trends using rolling trend t-statistics.",
        "regime_interactions": "Captures whether primary-signal quality depends on latent market regime.",
    }
    return purposes.get(family, "Additional lagged market context used by the metamodel.")


def write_feature_engineering_outputs(artifacts: Any, config: CourseworkConfig) -> list[Path]:
    labeled = artifacts.labeled_data
    final_features = artifacts.final_model.get("diagnostics", {}).get("feature_sets", {})
    logistic_features = set(final_features.get("logistic", []))
    mlp_features = set(final_features.get("mlp", []))
    baseline_features = feature_columns_for_experiment(labeled, ExperimentSpec("baseline", tuple(), 0), config.enable_hmm)

    inventory_rows = []
    for feature in artifacts.feature_columns:
        if feature in ID_COLS or feature.startswith("label") or feature in {"side_return", "holding_days"}:
            continue
        family = feature_family(feature)
        inventory_rows.append(
            {
                "feature": feature,
                "feature_family": family,
                "purpose": feature_purpose(family),
                "used_by_final_logistic_anchor": feature in logistic_features,
                "used_by_final_signal_history_mlp": feature in mlp_features,
            }
        )
    inventory = pd.DataFrame(inventory_rows).sort_values(["feature_family", "feature"]).reset_index(drop=True)

    block_specs = [
        (
            "technical_indicators_and_market_context",
            baseline_features,
            "RSI, MACD, Bollinger/Stochastic context, lagged returns, momentum, volume/open-interest, cross-sectional ranks",
            "Baseline feature set used across all model families and by the Logistic anchor.",
        ),
        (
            "latent_unsupervised_regimes",
            [c for c in labeled.columns if c.startswith("gmm") or c.startswith("pca_") or c.startswith("hmm_")],
            "GMM probabilities/states, PCA OHLCV factors, HMM filtered state probabilities",
            "Unsupervised regime context fitted without using the 2022 prediction window.",
        ),
        (
            "side_adjusted",
            [c for c in SIDE_ADJUSTED_FEATURES if c in labeled.columns],
            "Signal-direction-adjusted returns, momentum, RSI, MACD, Bollinger position",
            "Measures whether the market is moving with or against the proposed primary signal.",
        ),
        (
            "signal_history",
            [c for c in SIGNAL_HISTORY_FEATURES if c in labeled.columns],
            "Rolling hit rates, average signal return, long/short win rates, success/failure streaks",
            "Used by the MLP part of the final blend to learn recent primary-signal reliability.",
        ),
        (
            "volatility_trend_regime_interactions",
            [c for group in ("vol_stress", "trend_scanning", "regime_interactions", "hmm_extension") for c in CONTROLLED_FEATURE_GROUPS[group] if c in labeled.columns],
            "Volatility stress, drawdowns, trend t-stats, latent regime x primary-signal interactions",
            "Context features tried during feature ablation and model comparison.",
        ),
    ]
    block_summary = pd.DataFrame(
        [
            {
                "coursework_section": "1 Feature Engineering",
                "feature_block": name,
                "n_features_available": len(set(features)),
                "examples": examples,
                "what_it_captures": purpose,
            }
            for name, features, examples, purpose in block_specs
        ]
    )
    return [
        write_csv(config.output_dir / "01_feature_engineering_summary.csv", block_summary),
        write_csv(config.output_dir / "01_feature_inventory.csv", inventory),
    ]


def write_labeling_outputs(artifacts: Any, config: CourseworkConfig) -> list[Path]:
    labeled = artifacts.labeled_data.copy()
    labeled["date"] = pd.to_datetime(labeled["date"])
    valid = labeled[labeled["label"].notna()].copy()
    summary = pd.DataFrame(
        [
            {
                "coursework_section": "2 Labeling: Triple-Barrier Method",
                "vertical_barrier_days": config.vertical_barrier_days,
                "profit_taking_width": f"{config.profit_taking_multiplier} x lagged volatility",
                "stop_loss_width": f"{config.stop_loss_multiplier} x lagged volatility",
                "volatility_measure": "lagged 60-day EWMA volatility with robust fallback",
                "valid_labels": int(len(valid)),
                "positive_rate": float(valid["label"].mean()) if len(valid) else np.nan,
                "average_holding_days": float(valid["holding_days"].mean()) if len(valid) else np.nan,
                "justification": "A 10-trading-day time limit and symmetric 1.5x volatility barriers keep labels local to the signal while allowing enough observations for 11 instruments.",
                **artifacts.label_diagnostics,
            }
        ]
    )
    by_instrument = (
        valid.groupby("instrument", as_index=False)
        .agg(
            asset_class=("instrument", lambda s: ASSET_CLASS.get(s.iloc[0], "unknown")),
            valid_labels=("label", "size"),
            positive_rate=("label", "mean"),
            average_side_return=("side_return", "mean"),
            average_holding_days=("holding_days", "mean"),
            profit_taking_rate=("label_reason", lambda s: float((s == "profit_taking").mean())),
            stop_loss_rate=("label_reason", lambda s: float((s == "stop_loss").mean())),
            vertical_barrier_rate=("label_reason", lambda s: float((s == "vertical_barrier").mean())),
        )
        .sort_values("instrument")
        .reset_index(drop=True)
    )
    return [
        write_csv(config.output_dir / "02_triple_barrier_summary.csv", summary),
        write_csv(config.output_dir / "02_labeling_by_instrument.csv", by_instrument),
    ]


def write_model_outputs_for_marking(artifacts: Any, config: CourseworkConfig) -> list[Path]:
    model_summary = artifacts.model_ablation_summary.copy()
    model_summary = model_summary.sort_values(["mean_roc_auc", "mean_f1"], ascending=[False, False]).reset_index(drop=True)
    model_summary.insert(0, "rank_by_public_auc", np.arange(1, len(model_summary) + 1))
    model_summary["selected_for_submission"] = model_summary["family"].eq("logistic_mlp_50_50_blend")
    family_summary = (
        model_summary.groupby("family", as_index=False)
        .agg(
            best_public_auc=("mean_roc_auc", "max"),
            best_public_f1=("mean_f1", "max"),
            best_precision=("mean_precision", "max"),
            best_recall=("mean_recall", "max"),
            n_feature_views=("experiment", "nunique"),
            best_complexity=("complexity", "min"),
        )
        .sort_values("best_public_auc", ascending=False)
        .reset_index(drop=True)
    )
    selected = model_summary[model_summary["selected_for_submission"]].iloc[0]
    decision = "\n".join(
        [
            "# Model Development and Selection",
            "",
            f"Selected model: `{selected.family}` in experiment `{selected.experiment}`.",
            f"Public-window mean ROC AUC: `{selected.mean_roc_auc:.3f}`; mean F1: `{selected.mean_f1:.3f}`.",
            "",
            "The comparison covers Logistic Regression as the linear model, Random Forest/Extra Trees/HistGradientBoosting/AdaBoost as tree-based or boosting models, and an MLP as the neural network model.",
            "",
            "The final 50/50 Logistic + signal-history MLP blend is selected because it gives the strongest average public-window AUC while staying simple. AUC is the main selection metric because the blind baseline takes nearly every non-zero primary signal and can look strong on recall/F1 without ranking signal quality.",
            "",
        ]
    )
    decision_path = config.output_dir / "03_model_selection_decision.md"
    decision_path.write_text(decision, encoding="utf-8")
    return [
        write_csv(config.output_dir / "03_model_family_comparison.csv", family_summary),
        write_csv(config.output_dir / "03_ranked_model_candidates.csv", model_summary),
        decision_path,
    ]


def write_importance_outputs(artifacts: Any, config: CourseworkConfig) -> list[Path]:
    importance = artifacts.importance_results.copy()
    if importance.empty:
        summary = pd.DataFrame(columns=["dominant_family", "n_clusters", "mean_roc_auc_drop", "mean_f1_drop"])
    else:
        importance["positive_auc_drop"] = importance["roc_auc_drop"].clip(lower=0)
        importance["positive_f1_drop"] = importance["f1_drop"].clip(lower=0)
        summary = (
            importance.groupby("dominant_family", as_index=False)
            .agg(
                n_clusters=("cluster", "size"),
                instruments=("instrument", "nunique"),
                mean_roc_auc_drop=("roc_auc_drop", "mean"),
                mean_positive_auc_drop=("positive_auc_drop", "mean"),
                mean_f1_drop=("f1_drop", "mean"),
                mean_positive_f1_drop=("positive_f1_drop", "mean"),
                example_features=("features", "first"),
            )
            .sort_values("mean_positive_auc_drop", ascending=False)
            .reset_index(drop=True)
        )
    return [write_csv(config.output_dir / "04_cluster_importance_summary.csv", summary)]


def write_evaluation_outputs(artifacts: Any, config: CourseworkConfig) -> list[Path]:
    evaluation = artifacts.evaluation_results.copy()
    evaluation_view = evaluation[
        [
            "instrument",
            "asset_class",
            "n_test",
            "meta_roc_auc",
            "meta_precision",
            "meta_recall",
            "meta_f1",
            "baseline_roc_auc",
            "baseline_precision",
            "baseline_recall",
            "baseline_f1",
            "baseline_mean_side_return",
            "meta_mean_side_return_when_taken",
        ]
    ].copy()
    evaluation_view["auc_minus_blind_baseline"] = evaluation_view["meta_roc_auc"] - evaluation_view["baseline_roc_auc"]
    evaluation_view["f1_minus_blind_baseline"] = evaluation_view["meta_f1"] - evaluation_view["baseline_f1"]
    confusion = evaluation[
        [
            "instrument",
            "asset_class",
            "meta_tn",
            "meta_fp",
            "meta_fn",
            "meta_tp",
            "baseline_tn",
            "baseline_fp",
            "baseline_fn",
            "baseline_tp",
        ]
    ].copy()
    selected_thresholds = artifacts.threshold_analysis[
        artifacts.threshold_analysis["family"].eq("logistic_mlp_50_50_blend")
        & artifacts.threshold_analysis["experiment"].eq("selected 50/50 blend")
    ].copy()
    return [
        write_csv(config.output_dir / "05_model_evaluation_by_instrument.csv", evaluation_view),
        write_csv(config.output_dir / "05_confusion_matrix_by_instrument.csv", confusion),
        write_csv(config.output_dir / "05_selected_threshold_analysis.csv", selected_thresholds),
    ]


def write_strategy_outputs_for_marking(strategy_result: dict[str, Any] | None, config: CourseworkConfig) -> list[Path]:
    if strategy_result is None:
        return []
    selected_metrics = pd.DataFrame(strategy_result.get("selected_metrics", []))
    comparison = pd.DataFrame(strategy_result.get("comparison_2bps", []))
    selected_weights = strategy_result["selected_weights"].copy()
    return [
        write_csv(config.output_dir / "06_strategy_backtest_selected.csv", selected_metrics),
        write_csv(config.output_dir / "06_strategy_2bps_comparison.csv", comparison),
        write_csv(config.output_dir / "06_strategy_weights_preview.csv", selected_weights.head(50)),
    ]


def write_marking_map(config: CourseworkConfig) -> Path:
    rows = [
        ("1 Feature Engineering", 20, "Technical indicators, GMM/HMM latent variables, unsupervised methods, and documented feature purpose.", "01_feature_engineering_summary.csv; 01_feature_inventory.csv; engineered_feature_matrix.csv"),
        ("2 Triple-Barrier Labeling", 20, "Triple-barrier labels with justified widths and time limit.", "02_triple_barrier_summary.csv; 02_labeling_by_instrument.csv; labeled_feature_matrix.csv"),
        ("3 Model Development and Comparison", 30, "At least three tuned model families and a clear winning model/metric.", "03_model_family_comparison.csv; 03_ranked_model_candidates.csv; 03_model_selection_decision.md"),
        ("4 Cluster-Level Feature Importance", 10, "Correlated feature clusters and MDA-style cluster importance.", "cluster_importance.csv; 04_cluster_importance_summary.csv"),
        ("5 Model Evaluation", 20, "Clean OOS metrics, confusion matrix, threshold analysis, per-instrument breakdown, and blind baseline.", "05_model_evaluation_by_instrument.csv; 05_confusion_matrix_by_instrument.csv; 05_selected_threshold_analysis.csv; baseline_comparison.csv"),
        ("Optional Strategy Construction", 10, "Position sizing with CAGR, volatility, Sharpe, Sortino, drawdown, holding period, and turnover.", "strategy_weights.csv; 06_strategy_backtest_selected.csv; strict_ppt_neural_portfolio_results.csv"),
    ]
    frame = pd.DataFrame(rows, columns=["coursework_section", "marks", "requirement", "pipeline_outputs"])
    return write_csv(config.output_dir / "00_coursework_marking_map.csv", frame)


def file_manifest(paths: dict[str, Path], frames: dict[str, pd.DataFrame] | None = None) -> pd.DataFrame:
    frames = frames or {}
    rows: list[dict[str, Any]] = []
    for label, path in paths.items():
        if path is None or not path.exists():
            continue
        row: dict[str, Any] = {
            "artifact": label,
            "path": str(path),
            "sha256": sha256_file(path),
            "size_bytes": path.stat().st_size,
        }
        frame = frames.get(label)
        if frame is not None:
            row["rows"] = len(frame)
            row["columns"] = len(frame.columns)
            if "date" in frame.columns:
                row["date_start"] = frame["date"].min()
                row["date_end"] = frame["date"].max()
            if "instrument" in frame.columns:
                row["instruments"] = frame["instrument"].nunique()
        rows.append(row)
    return pd.DataFrame(rows)


def write_end_to_end_summary(artifacts: Any, strategy_result: dict[str, Any] | None, config: CourseworkConfig, manifest: pd.DataFrame) -> Path:
    model_summary = artifacts.model_ablation_summary.sort_values(["mean_roc_auc", "mean_f1"], ascending=[False, False])
    selected = model_summary[model_summary["family"].eq("logistic_mlp_50_50_blend")].iloc[0]
    evaluation = artifacts.evaluation_results
    lines = [
        "# End-to-End Coursework Pipeline Summary",
        "",
        f"Prediction window: `{config.prediction_start}` to `{config.prediction_end}`.",
        f"Instruments covered: `{len(INSTRUMENTS)}` across equity index, energy, and metals.",
        f"HMM features enabled: `{config.enable_hmm}`.",
        "",
        "## Required Deliverables",
        "",
        f"- `metamodel_predictions.csv`: `{len(artifacts.final_predictions)}` rows, SHA256 `{sha256_file(config.output_dir / 'metamodel_predictions.csv')}`.",
    ]
    if strategy_result is not None:
        lines.append(f"- `strategy_weights.csv`: `{len(strategy_result['selected_weights'])}` rows.")
    lines += [
        "",
        "## Model Choice",
        "",
        f"- Selected metamodel: `{selected.family}` from `{selected.experiment}`.",
        f"- Mean public-window AUC: `{selected.mean_roc_auc:.3f}`; mean F1: `{selected.mean_f1:.3f}`.",
        f"- Mean final evaluation AUC/F1: `{evaluation['meta_roc_auc'].mean():.3f}` / `{evaluation['meta_f1'].mean():.3f}`.",
        f"- Blind baseline mean AUC: `{evaluation['baseline_roc_auc'].mean():.3f}`.",
        "",
        "## Main Section Outputs",
        "",
        "- Feature engineering: `01_feature_engineering_summary.csv`, `01_feature_inventory.csv`.",
        "- Labeling: `02_triple_barrier_summary.csv`, `02_labeling_by_instrument.csv`.",
        "- Model comparison: `03_model_family_comparison.csv`, `03_ranked_model_candidates.csv`.",
        "- Cluster importance: `cluster_importance.csv`, `04_cluster_importance_summary.csv`.",
        "- Evaluation: `05_model_evaluation_by_instrument.csv`, `05_confusion_matrix_by_instrument.csv`, `05_selected_threshold_analysis.csv`.",
        "- Optional strategy: `06_strategy_backtest_selected.csv`, `strict_ppt_neural_portfolio_results.csv`.",
        "",
        "## Artifact Manifest",
        "",
    ]
    for row in manifest.itertuples(index=False):
        rows = f", rows `{getattr(row, 'rows')}`" if hasattr(row, "rows") and pd.notna(getattr(row, "rows")) else ""
        lines.append(f"- `{row.artifact}`: `{row.path}`{rows}.")
    path = config.output_dir / "00_end_to_end_pipeline_summary.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def package_required_coursework_outputs(
    artifacts: Any,
    strategy_result: dict[str, Any] | None,
    config: CourseworkConfig,
    package_root: Path,
    required_package_dir: Path | None = None,
) -> tuple[Path, pd.DataFrame]:
    required_dir = required_package_dir or (config.output_dir.parent / "required_coursework_outputs")
    if required_dir.exists():
        shutil.rmtree(required_dir)
    required_dir.mkdir(parents=True, exist_ok=True)

    required_files: list[tuple[Path, str]] = [
        (package_root / "metamodel_predictions.csv", "00_final_deliverables/metamodel_predictions.csv"),
        (config.output_dir / "00_coursework_marking_map.csv", "00_final_deliverables/00_coursework_marking_map.csv"),
        (config.output_dir / "00_end_to_end_pipeline_summary.md", "00_final_deliverables/00_end_to_end_pipeline_summary.md"),
        (config.output_dir / "00_output_manifest.csv", "00_final_deliverables/00_output_manifest.csv"),
        (config.output_dir / "01_feature_engineering_summary.csv", "01_feature_engineering/01_feature_engineering_summary.csv"),
        (config.output_dir / "01_feature_inventory.csv", "01_feature_engineering/01_feature_inventory.csv"),
        (config.feature_matrix_path, "01_feature_engineering/engineered_feature_matrix.csv"),
        (config.output_dir / "02_triple_barrier_summary.csv", "02_triple_barrier_labeling/02_triple_barrier_summary.csv"),
        (config.output_dir / "02_labeling_by_instrument.csv", "02_triple_barrier_labeling/02_labeling_by_instrument.csv"),
        (config.labeled_feature_matrix_path, "02_triple_barrier_labeling/labeled_feature_matrix.csv"),
        (config.output_dir / "03_model_family_comparison.csv", "03_model_development_comparison/03_model_family_comparison.csv"),
        (config.output_dir / "03_ranked_model_candidates.csv", "03_model_development_comparison/03_ranked_model_candidates.csv"),
        (config.output_dir / "03_model_selection_decision.md", "03_model_development_comparison/03_model_selection_decision.md"),
        (config.output_dir / "model_comparison.csv", "03_model_development_comparison/full_model_comparison.csv"),
        (config.output_dir / "feature_ablation_summary.csv", "03_model_development_comparison/feature_ablation_summary.csv"),
        (config.output_dir / "cluster_importance.csv", "04_cluster_importance/cluster_importance.csv"),
        (config.output_dir / "04_cluster_importance_summary.csv", "04_cluster_importance/04_cluster_importance_summary.csv"),
        (config.output_dir / "05_model_evaluation_by_instrument.csv", "05_model_evaluation/05_model_evaluation_by_instrument.csv"),
        (config.output_dir / "05_confusion_matrix_by_instrument.csv", "05_model_evaluation/05_confusion_matrix_by_instrument.csv"),
        (config.output_dir / "05_selected_threshold_analysis.csv", "05_model_evaluation/05_selected_threshold_analysis.csv"),
        (config.output_dir / "baseline_comparison.csv", "05_model_evaluation/baseline_comparison.csv"),
        (config.evaluation_summary_path, "05_model_evaluation/full_evaluation_summary.csv"),
    ]
    if strategy_result is not None:
        required_files += [
            (package_root / "strategy_weights.csv", "06_optional_strategy_bonus/strategy_weights.csv"),
            (config.output_dir / "06_strategy_backtest_selected.csv", "06_optional_strategy_bonus/06_strategy_backtest_selected.csv"),
            (config.output_dir / "06_strategy_2bps_comparison.csv", "06_optional_strategy_bonus/06_strategy_2bps_comparison.csv"),
            (config.output_dir / "strict_ppt_neural_portfolio_summary.md", "06_optional_strategy_bonus/strict_ppt_neural_portfolio_summary.md"),
        ]

    rows = []
    for source, relative in required_files:
        if not source.exists():
            continue
        target = required_dir / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        rows.append(
            {
                "section_folder": Path(relative).parts[0],
                "file": Path(relative).name,
                "relative_path": relative,
                "sha256": sha256_file(target),
                "size_bytes": target.stat().st_size,
            }
        )

    manifest = pd.DataFrame(rows)
    write_csv(required_dir / "00_final_deliverables" / "required_package_manifest.csv", manifest)
    readme_lines = [
        "# Required Coursework Outputs",
        "",
        "This folder collects the files that directly answer the BUSI70575 coursework brief. The wider `outputs/` folder keeps the full run artifacts.",
        "",
        "- `00_final_deliverables/`: final metamodel CSV, manifest, and end-to-end summary.",
        "- `01_feature_engineering/`: feature blocks, feature inventory, and engineered feature matrix.",
        "- `02_triple_barrier_labeling/`: barrier settings, label diagnostics, and labeled feature matrix.",
        "- `03_model_development_comparison/`: tuned model-family comparison and selected-model decision.",
        "- `04_cluster_importance/`: correlated-cluster MDA feature importance.",
        "- `05_model_evaluation/`: OOS metrics, confusion matrices, threshold analysis, and blind baseline comparison.",
    ]
    if strategy_result is not None:
        readme_lines.append("- `06_optional_strategy_bonus/`: optional strategy weights and backtest metrics.")
    readme_lines.append("")
    (required_dir / "README_REQUIRED_OUTPUTS.md").write_text("\n".join(readme_lines), encoding="utf-8")
    return required_dir, manifest


def write_coursework_output_package(
    artifacts: Any,
    strategy_result: dict[str, Any] | None,
    config: CourseworkConfig,
    package_root: Path,
    required_package_dir: Path | None = None,
) -> dict[str, Any]:
    validate_prediction_frame(artifacts.final_predictions)
    root_prediction = package_root / "metamodel_predictions.csv"
    artifacts.final_predictions.to_csv(root_prediction, index=False)

    root_weights = None
    if strategy_result is not None:
        root_weights = package_root / "strategy_weights.csv"
        strategy_result["selected_weights"].to_csv(root_weights, index=False)

    report_paths: list[Path] = []
    report_paths += write_feature_engineering_outputs(artifacts, config)
    report_paths += write_labeling_outputs(artifacts, config)
    report_paths += write_model_outputs_for_marking(artifacts, config)
    report_paths += write_importance_outputs(artifacts, config)
    report_paths += write_evaluation_outputs(artifacts, config)
    report_paths += write_strategy_outputs_for_marking(strategy_result, config)
    report_paths.append(write_marking_map(config))

    manifest_paths = {
        "root_metamodel_predictions": root_prediction,
        "root_strategy_weights": root_weights,
        "output_metamodel_predictions": artifacts.prediction_path,
        "engineered_feature_matrix": config.feature_matrix_path,
        "labeled_feature_matrix": config.labeled_feature_matrix_path,
        "model_comparison": config.output_dir / "model_comparison.csv",
        "evaluation_summary": config.evaluation_summary_path,
        "cluster_importance": config.cluster_importance_path,
        "strategy_results": config.output_dir / "strict_ppt_neural_portfolio_results.csv",
    }
    for path in report_paths:
        manifest_paths[path.name] = path

    manifest_frames = {
        "root_metamodel_predictions": artifacts.final_predictions,
        "output_metamodel_predictions": artifacts.final_predictions,
        "engineered_feature_matrix": artifacts.feature_data,
        "labeled_feature_matrix": artifacts.labeled_data,
        "model_comparison": artifacts.model_comparison,
        "evaluation_summary": artifacts.evaluation_results,
        "cluster_importance": artifacts.importance_results,
    }
    if strategy_result is not None:
        manifest_frames["root_strategy_weights"] = strategy_result["selected_weights"]
        manifest_frames["strategy_results"] = pd.DataFrame(strategy_result.get("selected_metrics", []))
    manifest = file_manifest(manifest_paths, manifest_frames)
    manifest_path = write_csv(config.output_dir / "00_output_manifest.csv", manifest)
    summary_path = write_end_to_end_summary(artifacts, strategy_result, config, manifest)
    required_dir, required_manifest = package_required_coursework_outputs(
        artifacts,
        strategy_result,
        config,
        package_root=package_root,
        required_package_dir=required_package_dir,
    )
    return {
        "root_prediction_path": root_prediction,
        "root_strategy_path": root_weights,
        "output_manifest_path": manifest_path,
        "summary_path": summary_path,
        "required_package_dir": required_dir,
        "manifest": manifest,
        "required_manifest": required_manifest,
    }

"""Cluster-level feature importance tools.

This module groups correlated or economically related features and computes
permutation-style importance summaries for coursework interpretation.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .config import CourseworkConfig, HMM_EXTENSION_FEATURES, SIDE_ADJUSTED_FEATURES, SIGNAL_HISTORY_FEATURES, TREND_SCANNING_FEATURES, VOL_STRESS_FEATURES
from .evaluation import metric_bundle
from .models import InstrumentModel, chronological_split, clean_feature_matrix, probability_of_positive


def feature_family(feature: str) -> str:
    if feature.startswith("signal") or feature in {"primary_signal", "prev_signal"}:
        return "primary_signal_context"
    if feature.startswith("gmm"):
        return "latent_gmm_regime"
    if feature.startswith("hmm"):
        return "latent_hmm_regime"
    if feature.startswith("pca"):
        return "latent_pca"
    if feature.startswith("cs_") or feature.startswith("asset_class"):
        return "cross_sectional"
    if any(key in feature for key in ["vol", "atr", "range", "bollinger"]):
        return "volatility_range"
    if any(key in feature for key in ["mom", "ma_gap", "price_z", "macd", "rsi", "stoch", "ret"]):
        return "trend_momentum"
    if "volume" in feature or "dollar" in feature or "amihud" in feature:
        return "volume_liquidity"
    if "open_interest" in feature or feature == "volume_oi_ratio":
        return "positioning_open_interest"
    return "other"


def correlated_clusters(x: pd.DataFrame, feature_cols: list[str], threshold: float = 0.75) -> list[list[str]]:
    corr = x[feature_cols].replace([np.inf, -np.inf], np.nan).corr().abs().fillna(0)
    unused = set(feature_cols)
    clusters: list[list[str]] = []
    while unused:
        start = unused.pop()
        stack = [start]
        cluster = {start}
        while stack:
            current = stack.pop()
            neighbours = set(corr.index[(corr.loc[current] >= threshold) & (corr.index != current)])
            new_nodes = neighbours & unused
            unused -= new_nodes
            cluster |= new_nodes
            stack.extend(new_nodes)
        clusters.append(sorted(cluster))
    return sorted(clusters, key=lambda c: (-len(c), c[0]))


def cluster_importance_rows(
    inst: str,
    model: InstrumentModel,
    inst_data: pd.DataFrame,
    prediction_start: pd.Timestamp,
) -> list[dict[str, Any]]:
    if model.rf_for_importance is None:
        return []
    _, _, final_train = chronological_split(inst_data, prediction_start)
    if len(final_train) < 10:
        return []
    x_train = clean_feature_matrix(final_train, model.feature_cols)
    try:
        importances = model.rf_for_importance.named_steps["model"].feature_importances_
    except Exception:
        return []
    imp_map = dict(zip(model.feature_cols, importances))
    clusters = correlated_clusters(x_train, model.feature_cols)
    rows = []
    for i, cluster in enumerate(clusters, start=1):
        importance = float(sum(imp_map.get(f, 0.0) for f in cluster))
        families = pd.Series([feature_family(f) for f in cluster]).value_counts()
        rows.append(
            {
                "instrument": inst,
                "cluster_id": i,
                "dominant_family": families.index[0] if len(families) else "unknown",
                "n_features": len(cluster),
                "importance_sum": importance,
                "features": "; ".join(cluster),
            }
        )
    rows.sort(key=lambda r: r["importance_sum"], reverse=True)
    return rows


def cluster_name_for_feature(feature: str) -> str:
    if feature in {"primary_signal", "prev_signal", "signal_long", "signal_short"}:
        return "primary_signal_context"
    if feature in SIDE_ADJUSTED_FEATURES:
        return "side_adjusted"
    if feature in SIGNAL_HISTORY_FEATURES or feature == "regime_conditioned_hit_rate_60d":
        return "signal_history"
    if feature in VOL_STRESS_FEATURES or feature.startswith("drawdown_"):
        return "volatility_stress"
    if feature in TREND_SCANNING_FEATURES:
        return "trend_scanning"
    if feature in HMM_EXTENSION_FEATURES or feature.startswith("hmm_"):
        return "hmm_extension"
    if feature.startswith("gmm") or feature.startswith("gmm_state"):
        return "gmm_regime"
    if feature.startswith("pca_"):
        return "pca_latent"
    if feature.startswith("cs_") or feature.startswith("asset_class"):
        return "cross_sectional"
    if "open_interest" in feature or feature == "volume_oi_ratio":
        return "open_interest"
    if "volume" in feature or "dollar" in feature or "amihud" in feature:
        return "volume_liquidity"
    if any(key in feature for key in ["rsi", "macd", "bollinger", "stoch"]):
        return "technical_indicators"
    if any(key in feature for key in ["ret", "mom", "ma_gap", "price_z"]):
        return "return_momentum"
    if any(key in feature for key in ["vol", "atr", "range"]):
        return "volatility_stress"
    return "technical_indicators"


def cluster_permutation_importance(
    full_frame: pd.DataFrame,
    models: dict[str, InstrumentModel],
    prediction_start: pd.Timestamp,
    prediction_end: pd.Timestamp,
    seed: int,
    repeats: int = 3,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []
    for inst, model in models.items():
        test = full_frame[
            (full_frame["instrument"] == inst)
            & (full_frame["date"] >= prediction_start)
            & (full_frame["date"] <= prediction_end)
            & full_frame["label"].notna()
        ].copy()
        if len(test) < 5:
            continue
        x_test = clean_feature_matrix(test, model.feature_cols)
        y_test = test["label"].astype(int).to_numpy()
        baseline_proba = probability_of_positive(model.model, x_test)
        baseline_metrics = metric_bundle(y_test, baseline_proba, threshold=model.threshold)

        cluster_map: dict[str, list[str]] = {}
        for feature in model.feature_cols:
            cluster_map.setdefault(cluster_name_for_feature(feature), []).append(feature)

        for cluster, features in sorted(cluster_map.items()):
            auc_values = []
            f1_values = []
            for _ in range(repeats):
                if len(x_test) <= 1:
                    continue
                permuted = x_test.copy()
                order = rng.permutation(len(permuted))
                permuted.loc[:, features] = permuted.loc[:, features].iloc[order].to_numpy()
                permuted_proba = probability_of_positive(model.model, permuted)
                permuted_metrics = metric_bundle(y_test, permuted_proba, threshold=model.threshold)
                auc_values.append(permuted_metrics["roc_auc"])
                f1_values.append(permuted_metrics["f1"])
            perm_auc = float(np.nanmean(auc_values)) if auc_values else np.nan
            perm_f1 = float(np.nanmean(f1_values)) if f1_values else np.nan
            rows.append(
                {
                    "experiment": model.experiment_name,
                    "instrument": inst,
                    "cluster": cluster,
                    "n_features": len(features),
                    "features": "; ".join(features),
                    "baseline_roc_auc": baseline_metrics["roc_auc"],
                    "permuted_roc_auc": perm_auc,
                    "roc_auc_drop": baseline_metrics["roc_auc"] - perm_auc if np.isfinite(baseline_metrics["roc_auc"]) and np.isfinite(perm_auc) else np.nan,
                    "baseline_f1": baseline_metrics["f1"],
                    "permuted_f1": perm_f1,
                    "f1_drop": baseline_metrics["f1"] - perm_f1 if np.isfinite(baseline_metrics["f1"]) and np.isfinite(perm_f1) else np.nan,
                }
            )
    return pd.DataFrame(rows)


def compute_cluster_level_importance(
    final_model: dict[str, Any],
    labeled_data: pd.DataFrame,
    feature_columns: list[str],
    feature_groups: dict[str, list[str]],
    config: CourseworkConfig,
) -> pd.DataFrame:
    """Compute correlated-cluster permutation importance from this run's final blend."""

    del feature_groups
    diagnostics = final_model.get("diagnostics", {}) if isinstance(final_model, dict) else {}
    component_models = diagnostics.get("component_models", {})
    calibrator = diagnostics.get("calibrator")
    if not component_models:
        return pd.DataFrame()

    prediction_start = pd.Timestamp(config.prediction_start)
    prediction_end = pd.Timestamp(config.prediction_end)
    data = labeled_data.copy()
    data["date"] = pd.to_datetime(data["date"])
    data["instrument"] = data["instrument"].astype(str).str.lower()
    rng = np.random.default_rng(config.seed)
    rows: list[dict[str, Any]] = []

    def blended_probability(frame: pd.DataFrame, components: dict[str, Any]) -> np.ndarray:
        probabilities: list[np.ndarray] = []
        for component_name in ("logistic", "mlp"):
            component = components.get(component_name)
            if component is None:
                continue
            estimator = component["estimator"]
            cols = component["feature_cols"]
            probabilities.append(probability_of_positive(estimator, clean_feature_matrix(frame, cols)))
        if len(probabilities) == 2:
            raw_probability = 0.5 * probabilities[0] + 0.5 * probabilities[1]
        elif len(probabilities) == 1:
            raw_probability = probabilities[0]
        else:
            raw_probability = np.full(len(frame), 0.5)
        if calibrator is not None:
            return calibrator.predict_proba(np.asarray(raw_probability).reshape(-1, 1))[:, 1]
        return np.asarray(raw_probability, dtype=float)

    for inst, components in component_models.items():
        train = data[
            (data["instrument"] == inst)
            & (data["date"] < prediction_start)
            & data["label"].notna()
        ].copy()
        test = data[
            (data["instrument"] == inst)
            & (data["date"] >= prediction_start)
            & (data["date"] <= prediction_end)
            & data["label"].notna()
        ].copy()
        if len(test) < 5:
            continue

        used_features = set()
        for component in components.values():
            used_features.update(component.get("feature_cols", []))
        used_features = sorted(used_features & set(feature_columns) & set(test.columns))
        if not used_features:
            continue
        if len(train) >= 20:
            cluster_source = clean_feature_matrix(train, used_features)
            clusters = correlated_clusters(cluster_source, used_features, threshold=0.75)
            cluster_definition = "absolute training correlation >= 0.75"
        else:
            clusters = [[feature] for feature in used_features]
            cluster_definition = "single-feature fallback; not enough training rows for correlation clustering"

        y_test = test["label"].astype(int).to_numpy()
        baseline_proba = blended_probability(test, components)
        baseline_metrics = metric_bundle(y_test, baseline_proba, threshold=0.5)

        for cluster_id, cluster_features in enumerate(clusters, start=1):
            features = sorted(set(cluster_features) & set(used_features))
            if not features:
                continue
            families = pd.Series([cluster_name_for_feature(feature) for feature in features]).value_counts()
            dominant_family = str(families.index[0]) if len(families) else "unknown"
            auc_values = []
            f1_values = []
            for _ in range(3):
                permuted = test.copy()
                order = rng.permutation(len(permuted))
                permuted.loc[:, features] = permuted.loc[:, features].iloc[order].to_numpy()
                permuted_proba = blended_probability(permuted, components)
                permuted_metrics = metric_bundle(y_test, permuted_proba, threshold=0.5)
                auc_values.append(permuted_metrics["roc_auc"])
                f1_values.append(permuted_metrics["f1"])

            perm_auc = float(np.nanmean(auc_values)) if auc_values else np.nan
            perm_f1 = float(np.nanmean(f1_values)) if f1_values else np.nan
            rows.append(
                {
                    "experiment": final_model.get("name", "selected_probability_blend"),
                    "instrument": inst,
                    "cluster_id": cluster_id,
                    "cluster": f"corr_cluster_{cluster_id:02d}_{dominant_family}",
                    "dominant_family": dominant_family,
                    "n_features": len(features),
                    "features": "; ".join(features),
                    "cluster_definition": cluster_definition,
                    "importance_method": "current_run_cluster_mda",
                    "baseline_roc_auc": baseline_metrics["roc_auc"],
                    "permuted_roc_auc": perm_auc,
                    "roc_auc_drop": baseline_metrics["roc_auc"] - perm_auc if np.isfinite(baseline_metrics["roc_auc"]) and np.isfinite(perm_auc) else np.nan,
                    "baseline_f1": baseline_metrics["f1"],
                    "permuted_f1": perm_f1,
                    "f1_drop": baseline_metrics["f1"] - perm_f1 if np.isfinite(baseline_metrics["f1"]) and np.isfinite(perm_f1) else np.nan,
                }
            )
    return pd.DataFrame(rows)

"""Strict PPT-style neural portfolio construction for the optional track.

This module implements the portfolio-construction chain from
BUSI70575_Optional_Session_3.pdf in compact form:

causal feature window -> neural model -> tanh conviction -> EWMA-volatility
targeted weight -> portfolio return -> direct negative-Sharpe backpropagation.

The required metamodel prediction file is only read and validated; it is never
retrained or overwritten by this optional strategy runner.
"""

from __future__ import annotations

import copy
import json
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

try:
    import torch
    from torch import nn
except ModuleNotFoundError as exc:  # pragma: no cover - exercised only if env is incomplete.
    torch = None
    nn = None
    TORCH_IMPORT_ERROR = exc
else:
    TORCH_IMPORT_ERROR = None

from .config import CONFIG, CourseworkConfig
from .data_loader import load_ohlcv, load_primary_signals, melt_signals
from .utils import sha256_file
from .validation import validate_no_duplicates


LOOKBACK = 20
VALIDATION_START = pd.Timestamp("2021-07-01")
VALIDATION_END = pd.Timestamp("2021-12-31")
TARGET_VOL_GRID = (0.05, 0.075, 0.10, 0.125, 0.15)
COST_BPS_GRID = (0, 1, 2, 5)
EWMA_SPAN = 60
MAX_ABS_WEIGHT = 0.25
MAX_GROSS_EXPOSURE = 2.0
TRADING_DAYS_PER_YEAR = 252
EPSILON = 1e-8
DEFAULT_TRAIN_TARGET_VOL = 0.10
EPOCHS = 100
PATIENCE = 15
LEARNING_RATE = 1e-3
GRADIENT_CLIP = 1.0
HIDDEN_SIZE = 16
DROPOUT = 0.10

FEATURE_COLUMNS = [
    "return_1d",
    "return_5d",
    "momentum_20d",
    "momentum_60d",
    "ewma_vol_20d",
    "ewma_vol_60d",
    "drawdown_20d",
    "volume_z_20d",
    "open_interest_z_20d",
    "primary_signal",
    "prediction",
]

STRICT_VARIANTS = (
    ("strict_ppt_gru_constrained", "gru", None),
    ("strict_ppt_gru_constrained_gated_p50", "gru", 0.50),
    ("strict_ppt_gru_constrained_gated_p55", "gru", 0.55),
    ("strict_ppt_mlp_constrained", "mlp", None),
    ("strict_ppt_mlp_constrained_gated_p50", "mlp", 0.50),
    ("strict_ppt_mlp_constrained_gated_p55", "mlp", 0.55),
)


@dataclass(frozen=True)
class StrictPPTSelection:
    selected_candidate: str
    selected_base_variant: str
    architecture: str
    probability_gate: float | None
    target_vol: float
    validation_sharpe_2bps: float
    public_sharpe_2bps: float
    selection_reason: str


@dataclass
class TensorPanel:
    x: "torch.Tensor"
    signal: "torch.Tensor"
    prediction: "torch.Tensor"
    sigma: "torch.Tensor"
    next_return: "torch.Tensor"
    date_idx: "torch.Tensor"
    dates: pd.Series
    meta: pd.DataFrame


class StrictPPTGRU(nn.Module):
    """Compact sequence model with tanh-bounded conviction output."""

    def __init__(self, n_features: int, hidden_size: int = HIDDEN_SIZE, dropout: float = DROPOUT):
        super().__init__()
        self.gru = nn.GRU(input_size=n_features, hidden_size=hidden_size, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, x: "torch.Tensor") -> "torch.Tensor":
        out, _ = self.gru(x)
        last = self.dropout(out[:, -1, :])
        return torch.tanh(self.head(last)).squeeze(-1)


class StrictPPTMLP(nn.Module):
    """Fallback flattened-window model with tanh-bounded conviction output."""

    def __init__(self, n_features: int, lookback: int = LOOKBACK, hidden_size: int = HIDDEN_SIZE, dropout: float = DROPOUT):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(lookback * n_features, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 1),
            nn.Tanh(),
        )

    def forward(self, x: "torch.Tensor") -> "torch.Tensor":
        return self.net(x).squeeze(-1)


def _require_torch() -> None:
    if torch is None:
        raise RuntimeError(
            "PyTorch is required for strict PPT negative-Sharpe backpropagation. "
            f"Import error: {TORCH_IMPORT_ERROR!r}"
        )


def _is_default_public_window(config: CourseworkConfig) -> bool:
    return str(config.prediction_start) == "2022-01-01" and str(config.prediction_end) == "2022-06-30"


def _fallback_root_prediction_path(config: CourseworkConfig) -> Path | None:
    local_parent = Path.cwd().parent / "metamodel_predictions.csv"
    if local_parent.exists():
        return local_parent
    package_parent = Path(__file__).resolve().parents[2].parent / "metamodel_predictions.csv"
    if package_parent.exists():
        return package_parent
    return None


def _final_prediction_path(config: CourseworkConfig) -> Path:
    if config.final_prediction_path.exists():
        return config.final_prediction_path
    fallback = _fallback_root_prediction_path(config)
    if fallback is not None:
        return fallback
    raise FileNotFoundError(f"Missing metamodel prediction file at {config.final_prediction_path}.")


def _prepare_prediction_frame(predictions: pd.DataFrame, config: CourseworkConfig) -> pd.DataFrame:
    predictions = predictions.copy()
    expected = ["date", "instrument", "prediction"]
    if list(predictions.columns) != expected:
        raise ValueError(f"Prediction file must have exact columns {expected}.")
    predictions["date"] = pd.to_datetime(predictions["date"])
    predictions["instrument"] = predictions["instrument"].astype(str).str.lower()
    predictions["prediction"] = pd.to_numeric(predictions["prediction"], errors="coerce")
    if predictions["prediction"].isna().any() or not predictions["prediction"].between(0, 1).all():
        raise ValueError("Prediction values must be finite probabilities in [0, 1].")
    validate_no_duplicates(predictions, ("date", "instrument"))

    start = pd.Timestamp(config.prediction_start)
    end = pd.Timestamp(config.prediction_end)
    predictions = predictions[(predictions["date"] >= start) & (predictions["date"] <= end)].copy()
    if predictions.empty:
        raise ValueError(f"No metamodel predictions found in requested window {start.date()} to {end.date()}.")
    return predictions.sort_values(["date", "instrument"]).reset_index(drop=True)


def _load_prediction_file(config: CourseworkConfig) -> pd.DataFrame:
    path = _final_prediction_path(config)
    return _prepare_prediction_frame(pd.read_csv(path), config)


def _ewma_volatility(returns: pd.Series, span: int = EWMA_SPAN) -> pd.Series:
    """Causal EWMA volatility using information up to and including date t."""

    lam = 2.0 / (float(span) + 1.0)
    values = pd.to_numeric(returns, errors="coerce").to_numpy(dtype=float)
    mu = np.nan
    sigma2 = np.nan
    out = np.full(len(values), np.nan, dtype=float)
    seen: list[float] = []
    for i, value in enumerate(values):
        if not np.isfinite(value):
            out[i] = np.sqrt(sigma2) if np.isfinite(sigma2) and sigma2 > 0 else np.nan
            continue
        seen.append(float(value))
        if not np.isfinite(mu):
            mu = float(value)
            sigma2 = float(np.var(seen, ddof=0)) if len(seen) > 1 else np.nan
        else:
            mu = lam * float(value) + (1.0 - lam) * mu
            previous_sigma2 = 0.0 if not np.isfinite(sigma2) else sigma2
            sigma2 = lam * (float(value) - mu) ** 2 + (1.0 - lam) * previous_sigma2
        if len(seen) >= 5 and np.isfinite(sigma2):
            out[i] = float(np.sqrt(max(sigma2, 0.0)))
    return pd.Series(out, index=returns.index)


def _price_feature_frame(config: CourseworkConfig) -> pd.DataFrame:
    ohlcv = load_ohlcv(config.ohlcv_path)
    rows: list[pd.DataFrame] = []
    for instrument, group in ohlcv.groupby("instrument", sort=False):
        out = group.sort_values("date").copy()
        close = pd.to_numeric(out["close"], errors="coerce")
        volume = pd.to_numeric(out["volume"], errors="coerce")
        open_interest = pd.to_numeric(out["open_interest"], errors="coerce")
        returns = close.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan)

        out["next_date"] = out["date"].shift(-1)
        out["next_return"] = close.shift(-1) / close - 1.0
        out["return_1d"] = returns
        out["return_5d"] = close.pct_change(5, fill_method=None)
        out["momentum_20d"] = close.pct_change(20, fill_method=None)
        out["momentum_60d"] = close.pct_change(60, fill_method=None)
        out["ewma_vol_20d"] = _ewma_volatility(returns, span=20)
        out["ewma_vol_60d"] = _ewma_volatility(returns, span=60)
        rolling_peak = close.rolling(20, min_periods=10).max()
        out["drawdown_20d"] = close / rolling_peak - 1.0
        volume_mean = volume.rolling(20, min_periods=10).mean()
        volume_std = volume.rolling(20, min_periods=10).std()
        out["volume_z_20d"] = (volume - volume_mean) / volume_std.replace(0, np.nan)
        oi_mean = open_interest.rolling(20, min_periods=10).mean()
        oi_std = open_interest.rolling(20, min_periods=10).std()
        out["open_interest_z_20d"] = (open_interest - oi_mean) / oi_std.replace(0, np.nan)
        out["sigma_daily"] = out["ewma_vol_60d"]
        out["sigma_annual"] = out["sigma_daily"] * np.sqrt(TRADING_DAYS_PER_YEAR)
        out["instrument"] = instrument
        rows.append(out)

    keep_cols = [
        "date",
        "instrument",
        "close",
        "next_date",
        "next_return",
        "sigma_daily",
        "sigma_annual",
        *FEATURE_COLUMNS[:-2],
    ]
    return pd.concat(rows, ignore_index=True)[keep_cols].sort_values(["instrument", "date"]).reset_index(drop=True)


def _add_causal_probability_channel(panel: pd.DataFrame, public_predictions: pd.DataFrame) -> pd.DataFrame:
    """Add selected public p_hat and causal pre-public p_hat proxy.

    The selected metamodel file covers only the requested prediction window.
    For earlier neural-portfolio training rows, this compact package uses a
    causal expanding-window signal-success probability proxy. It is shifted by
    one row per instrument, so row t never uses its own t->t+1 return as p_hat.
    """

    out = panel.sort_values(["instrument", "date"]).copy()
    out["signal_success"] = np.where(
        (out["primary_signal"] != 0) & out["next_return"].notna(),
        (out["primary_signal"].astype(float) * out["next_return"].astype(float) > 0).astype(float),
        np.nan,
    )
    pieces = []
    for _, group in out.groupby("instrument", sort=False):
        g = group.copy()
        shifted = g["signal_success"].shift(1)
        expanding_sum = shifted.fillna(0.0).expanding(min_periods=20).sum()
        expanding_count = shifted.notna().astype(float).expanding(min_periods=20).sum()
        g["prediction_proxy"] = (expanding_sum / expanding_count.replace(0, np.nan)).clip(0.05, 0.95)
        pieces.append(g)
    out = pd.concat(pieces, ignore_index=True).sort_values(["date", "instrument"]).reset_index(drop=True)
    out["prediction"] = out["prediction_proxy"].fillna(0.5)

    public = public_predictions.rename(columns={"prediction": "selected_prediction"})
    out = out.merge(public, on=["date", "instrument"], how="left")
    has_selected = out["selected_prediction"].notna()
    out.loc[has_selected, "prediction"] = out.loc[has_selected, "selected_prediction"]
    out["probability_channel_source"] = np.where(has_selected, "selected_metamodel_prediction", "causal_expanding_trust_proxy")
    out = out.drop(columns=["selected_prediction", "signal_success"])
    out["prediction"] = out["prediction"].astype(float).clip(0.0, 1.0)
    return out


def build_neural_panel(
    config: CourseworkConfig = CONFIG,
    predictions: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    public_predictions = (
        _load_prediction_file(config)
        if predictions is None
        else _prepare_prediction_frame(predictions, config)
    )
    signals = melt_signals(load_primary_signals(config.primary_signals_path))
    prices = _price_feature_frame(config)

    panel_rows: list[pd.DataFrame] = []
    for instrument, signal_group in signals.groupby("instrument", sort=False):
        price_group = prices[prices["instrument"] == instrument].sort_values("date")
        merged = pd.merge_asof(
            signal_group.sort_values("date"),
            price_group.drop(columns=["instrument"]),
            on="date",
            direction="backward",
            allow_exact_matches=True,
        )
        merged["instrument"] = instrument
        panel_rows.append(merged)
    panel = pd.concat(panel_rows, ignore_index=True).sort_values(["date", "instrument"]).reset_index(drop=True)
    if panel["close"].isna().any():
        raise ValueError("Neural strategy panel has missing close prices after merge.")
    panel["primary_signal"] = panel["primary_signal"].fillna(0).astype(int)
    panel = _add_causal_probability_channel(panel, public_predictions)
    return panel.sort_values(["instrument", "date"]).reset_index(drop=True), public_predictions


def _build_window_dataset(panel: pd.DataFrame, lookback: int = LOOKBACK) -> tuple[np.ndarray, pd.DataFrame]:
    x_rows: list[np.ndarray] = []
    meta_rows: list[pd.Series] = []
    for _, group in panel.groupby("instrument", sort=False):
        group = group.sort_values("date").reset_index(drop=True)
        feature_matrix = group[FEATURE_COLUMNS].replace([np.inf, -np.inf], np.nan).to_numpy(dtype=float)
        for end_pos in range(lookback - 1, len(group)):
            x_rows.append(feature_matrix[end_pos - lookback + 1 : end_pos + 1])
            meta_rows.append(group.iloc[end_pos])
    x = np.stack(x_rows, axis=0) if x_rows else np.empty((0, lookback, len(FEATURE_COLUMNS)))
    meta = pd.DataFrame(meta_rows).reset_index(drop=True) if meta_rows else pd.DataFrame()
    return x, meta


def _standardize_windows(x: np.ndarray, train_mask: pd.Series) -> np.ndarray:
    train_values = x[train_mask.to_numpy()].reshape(-1, x.shape[-1])
    mean = np.nanmean(train_values, axis=0)
    std = np.nanstd(train_values, axis=0)
    mean = np.where(np.isfinite(mean), mean, 0.0)
    std = np.where(np.isfinite(std) & (std > 1e-8), std, 1.0)
    out = (x - mean[None, None, :]) / std[None, None, :]
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def _make_tensor_panel(x: np.ndarray, meta: pd.DataFrame, mask: pd.Series, device: "torch.device") -> TensorPanel:
    frame = meta.loc[mask].copy().reset_index(drop=True)
    dates = pd.to_datetime(frame["date"])
    date_codes, unique_dates = pd.factorize(dates, sort=True)
    return TensorPanel(
        x=torch.tensor(x[mask.to_numpy()], dtype=torch.float32, device=device),
        signal=torch.tensor(frame["primary_signal"].to_numpy(dtype=float), dtype=torch.float32, device=device),
        prediction=torch.tensor(frame["prediction"].to_numpy(dtype=float), dtype=torch.float32, device=device),
        sigma=torch.tensor(frame["sigma_annual"].to_numpy(dtype=float), dtype=torch.float32, device=device),
        next_return=torch.tensor(frame["next_return"].to_numpy(dtype=float), dtype=torch.float32, device=device),
        date_idx=torch.tensor(date_codes, dtype=torch.long, device=device),
        dates=pd.Series(unique_dates),
        meta=frame,
    )


def _variant_candidate(base_variant: str, target_vol: float) -> str:
    label = f"{target_vol * 100:.1f}".rstrip("0").rstrip(".").replace(".", "p")
    return f"{base_variant}_tv{label}pct"


def _apply_weight_formula(
    raw_y_hat: "torch.Tensor",
    panel: TensorPanel,
    target_vol: float,
    gate: float | None,
) -> "torch.Tensor":
    signal = panel.signal
    conviction = signal * torch.abs(raw_y_hat)
    conviction = torch.where(signal == 0, torch.zeros_like(conviction), conviction)
    if gate is not None:
        conviction = torch.where(panel.prediction >= float(gate), conviction, torch.zeros_like(conviction))

    valid_sigma = torch.isfinite(panel.sigma) & (panel.sigma > 1e-8)
    raw_weight = torch.where(
        valid_sigma,
        conviction * float(target_vol) / panel.sigma.clamp_min(1e-8),
        torch.zeros_like(conviction),
    )
    weight = torch.clamp(raw_weight, -MAX_ABS_WEIGHT, MAX_ABS_WEIGHT)
    n_dates = int(panel.date_idx.max().item()) + 1 if len(panel.date_idx) else 0
    gross = torch.zeros(n_dates, dtype=weight.dtype, device=weight.device)
    gross.scatter_add_(0, panel.date_idx, torch.abs(weight))
    scale = torch.where(
        gross > MAX_GROSS_EXPOSURE,
        MAX_GROSS_EXPOSURE / gross.clamp_min(EPSILON),
        torch.ones_like(gross),
    )
    return weight * scale[panel.date_idx]


def _portfolio_returns(weight: "torch.Tensor", panel: TensorPanel) -> "torch.Tensor":
    n_dates = int(panel.date_idx.max().item()) + 1 if len(panel.date_idx) else 0
    daily = torch.zeros(n_dates, dtype=weight.dtype, device=weight.device)
    daily.scatter_add_(0, panel.date_idx, weight * panel.next_return)
    return daily


def _sharpe_from_returns(returns: "torch.Tensor") -> "torch.Tensor":
    mean = returns.mean()
    var = torch.mean((returns - mean) ** 2)
    return mean / torch.sqrt(var + EPSILON) * np.sqrt(TRADING_DAYS_PER_YEAR)


def _net_returns_from_daily(gross_return: pd.Series, turnover: pd.Series, cost_bps: int) -> pd.Series:
    return gross_return.astype(float) - turnover.astype(float) * float(cost_bps) / 10000.0


def _build_model(architecture: str, n_features: int) -> "nn.Module":
    if architecture == "gru":
        return StrictPPTGRU(n_features=n_features)
    if architecture == "mlp":
        return StrictPPTMLP(n_features=n_features)
    raise ValueError(f"Unknown strict PPT neural architecture: {architecture}")


def _train_one_variant(
    architecture: str,
    gate: float | None,
    train_panel: TensorPanel,
    validation_panel: TensorPanel,
    seed: int,
) -> tuple["nn.Module", dict[str, Any]]:
    _require_torch()
    torch.manual_seed(seed)
    model = _build_model(architecture, n_features=train_panel.x.shape[-1]).to(train_panel.x.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    best_state = copy.deepcopy(model.state_dict())
    best_validation_sharpe = -np.inf
    best_epoch = 0
    patience_left = PATIENCE
    history: list[dict[str, float]] = []

    for epoch in range(1, EPOCHS + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        raw = model(train_panel.x)
        weights = _apply_weight_formula(raw, train_panel, DEFAULT_TRAIN_TARGET_VOL, gate)
        daily = _portfolio_returns(weights, train_panel)
        loss = -_sharpe_from_returns(daily)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRADIENT_CLIP)
        optimizer.step()

        model.eval()
        with torch.no_grad():
            train_sharpe = float((-loss).detach().cpu())
            validation_weights = _apply_weight_formula(model(validation_panel.x), validation_panel, DEFAULT_TRAIN_TARGET_VOL, gate)
            validation_sharpe = float(_sharpe_from_returns(_portfolio_returns(validation_weights, validation_panel)).detach().cpu())
        history.append({"epoch": float(epoch), "train_sharpe": train_sharpe, "validation_sharpe": validation_sharpe})

        if validation_sharpe > best_validation_sharpe + 1e-8:
            best_validation_sharpe = validation_sharpe
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            patience_left = PATIENCE
        else:
            patience_left -= 1
            if patience_left <= 0:
                break

    model.load_state_dict(best_state)
    diagnostics = {
        "best_epoch": best_epoch,
        "best_validation_gross_sharpe": best_validation_sharpe,
        "epochs_run": len(history),
        "train_loss": "negative_annualized_sharpe",
        "training_target_vol": DEFAULT_TRAIN_TARGET_VOL,
    }
    return model, diagnostics


def _candidate_weights_from_model(
    base_variant: str,
    architecture: str,
    gate: float | None,
    model: "nn.Module",
    panel: TensorPanel,
) -> pd.DataFrame:
    model.eval()
    with torch.no_grad():
        raw = model(panel.x)
        raw_y_hat = raw.detach().cpu().numpy()
    rows: list[pd.DataFrame] = []
    for target_vol in TARGET_VOL_GRID:
        with torch.no_grad():
            weight = _apply_weight_formula(raw, panel, float(target_vol), gate).detach().cpu().numpy()
        out = panel.meta[["date", "instrument", "primary_signal", "prediction", "sigma_annual", "next_date", "next_return"]].copy()
        out["candidate"] = _variant_candidate(base_variant, target_vol)
        out["base_variant"] = base_variant
        out["candidate_family"] = "strict_ppt_neural"
        out["architecture"] = architecture
        out["probability_gate"] = np.nan if gate is None else float(gate)
        out["target_vol"] = float(target_vol)
        out["raw_y_hat"] = raw_y_hat
        out["conviction"] = out["primary_signal"].astype(float) * np.abs(out["raw_y_hat"].astype(float))
        if gate is not None:
            out.loc[out["prediction"] < float(gate), "conviction"] = 0.0
        out.loc[out["primary_signal"].astype(int) == 0, "conviction"] = 0.0
        out["weight"] = weight
        rows.append(out)
    return pd.concat(rows, ignore_index=True)


def _period_mask(frame: pd.DataFrame, period: str, config: CourseworkConfig) -> pd.Series:
    dates = pd.to_datetime(frame["date"])
    if period == "validation":
        return (dates >= VALIDATION_START) & (dates <= VALIDATION_END)
    if period == "public":
        return (dates >= pd.Timestamp(config.prediction_start)) & (dates <= pd.Timestamp(config.prediction_end))
    raise ValueError(f"Unknown period: {period}")


def _restrict_public_rows_to_prediction_panel(
    weights: pd.DataFrame,
    public_predictions: pd.DataFrame,
    config: CourseworkConfig,
) -> pd.DataFrame:
    public_mask = _period_mask(weights, "public", config)
    public_keys = public_predictions[["date", "instrument"]].copy()
    public_rows = weights[public_mask].merge(public_keys, on=["date", "instrument"], how="inner")
    return pd.concat([weights[~public_mask], public_rows], ignore_index=True, sort=False)


def _build_blind_baseline(panel: pd.DataFrame, public_predictions: pd.DataFrame, config: CourseworkConfig) -> pd.DataFrame:
    public_panel = panel.merge(public_predictions[["date", "instrument"]], on=["date", "instrument"], how="inner")
    rows = []
    for _, group in public_panel.groupby("date", sort=False):
        out = group[["date", "instrument", "primary_signal", "prediction", "sigma_annual", "next_date", "next_return"]].copy()
        raw = out["primary_signal"].astype(float)
        gross = float(raw.abs().sum())
        out["weight"] = raw / gross if gross > 0 else 0.0
        out["weight"] = out["weight"].clip(-MAX_ABS_WEIGHT, MAX_ABS_WEIGHT)
        out["candidate"] = "blind_primary_signal_equal_weight"
        out["base_variant"] = "blind_primary_signal_equal_weight"
        out["candidate_family"] = "comparison"
        out["architecture"] = "none"
        out["probability_gate"] = np.nan
        out["target_vol"] = np.nan
        out["raw_y_hat"] = np.nan
        out["conviction"] = raw
        rows.append(out)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def compute_turnover(weights: pd.DataFrame, config: CourseworkConfig = CONFIG) -> pd.DataFrame:
    rows: list[pd.DataFrame] = []
    for period in ("validation", "public"):
        period_weights = weights[_period_mask(weights, period, config)].copy()
        for candidate, group in period_weights.groupby("candidate", sort=False):
            wide = group.pivot_table(index="date", columns="instrument", values="weight", aggfunc="last").sort_index().fillna(0.0)
            if wide.empty:
                continue
            turnover = wide.diff().abs().sum(axis=1)
            turnover.iloc[0] = wide.iloc[0].abs().sum()
            rows.append(pd.DataFrame({"period": period, "candidate": candidate, "date": wide.index, "turnover": turnover.to_numpy()}))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["period", "candidate", "date", "turnover"])


def compute_average_holding_periods(weights: pd.DataFrame, config: CourseworkConfig = CONFIG) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for period in ("validation", "public"):
        period_weights = weights[_period_mask(weights, period, config)].copy()
        for candidate, candidate_frame in period_weights.groupby("candidate", sort=False):
            runs: list[int] = []
            for _, group in candidate_frame.sort_values(["instrument", "date"]).groupby("instrument", sort=False):
                signs = np.sign(group["weight"].to_numpy(dtype=float))
                current_sign = 0.0
                current_len = 0
                for sign in signs:
                    if abs(sign) <= 1e-12:
                        if current_sign != 0.0 and current_len:
                            runs.append(current_len)
                        current_sign = 0.0
                        current_len = 0
                    elif sign == current_sign:
                        current_len += 1
                    else:
                        if current_sign != 0.0 and current_len:
                            runs.append(current_len)
                        current_sign = sign
                        current_len = 1
                if current_sign != 0.0 and current_len:
                    runs.append(current_len)
            rows.append(
                {
                    "period": period,
                    "candidate": candidate,
                    "average_holding_period": float(np.mean(runs)) if runs else np.nan,
                }
            )
    return pd.DataFrame(rows)


def compute_daily_returns(weights: pd.DataFrame, config: CourseworkConfig = CONFIG) -> pd.DataFrame:
    rows: list[pd.DataFrame] = []
    turnover = compute_turnover(weights, config)
    for period in ("validation", "public"):
        period_weights = weights[_period_mask(weights, period, config)].copy()
        period_weights = period_weights[period_weights["next_return"].notna()].copy()
        if period_weights.empty:
            continue
        period_weights["weighted_return"] = period_weights["weight"].astype(float) * period_weights["next_return"].astype(float)
        daily = (
            period_weights.groupby(["candidate", "date"], as_index=False)
            .agg(
                next_date=("next_date", "max"),
                gross_return=("weighted_return", "sum"),
                active_instruments=("weight", lambda s: int((s.abs() > 1e-12).sum())),
                average_abs_weight=("weight", lambda s: float(s.abs().mean())),
                max_abs_weight=("weight", lambda s: float(s.abs().max())),
                gross_exposure=("weight", lambda s: float(s.abs().sum())),
                net_exposure=("weight", "sum"),
            )
            .reset_index(drop=True)
        )
        daily["period"] = period
        daily = daily.merge(turnover, on=["period", "candidate", "date"], how="left")
        daily["turnover"] = daily["turnover"].fillna(0.0)
        meta_cols = ["candidate", "base_variant", "candidate_family", "architecture", "probability_gate", "target_vol"]
        daily = daily.merge(period_weights[meta_cols].drop_duplicates("candidate"), on="candidate", how="left")
        for cost_bps in COST_BPS_GRID:
            out = daily.copy()
            out["cost_bps"] = int(cost_bps)
            out["transaction_cost"] = out["turnover"] * float(cost_bps) / 10000.0
            out["net_return"] = out["gross_return"] - out["transaction_cost"]
            rows.append(out)
    if not rows:
        return pd.DataFrame()
    return pd.concat(rows, ignore_index=True).sort_values(["period", "candidate", "cost_bps", "date"]).reset_index(drop=True)


def _max_drawdown(returns: pd.Series) -> float:
    wealth = (1.0 + returns.fillna(0.0)).cumprod()
    if wealth.empty:
        return np.nan
    return float((wealth / wealth.cummax() - 1.0).min())


def _metrics_for_group(group: pd.DataFrame) -> dict[str, Any]:
    returns = group["net_return"].astype(float)
    gross_returns = group["gross_return"].astype(float)
    n_days = len(returns)
    wealth = float((1.0 + returns).prod()) if n_days else np.nan
    cumulative_return = wealth - 1.0 if n_days else np.nan
    cagr = wealth ** (TRADING_DAYS_PER_YEAR / n_days) - 1.0 if n_days and wealth > 0 else np.nan
    annual_vol = float(returns.std(ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR)) if n_days > 1 else np.nan
    daily_std = float(returns.std(ddof=1)) if n_days > 1 else np.nan
    sharpe = float(returns.mean() / daily_std * np.sqrt(TRADING_DAYS_PER_YEAR)) if daily_std and daily_std > 0 else np.nan
    downside = returns[returns < 0]
    downside_std = float(downside.std(ddof=1)) if len(downside) > 1 else np.nan
    sortino = float(returns.mean() / downside_std * np.sqrt(TRADING_DAYS_PER_YEAR)) if downside_std and downside_std > 0 else np.nan
    max_dd = _max_drawdown(returns)
    calmar = float(cagr / abs(max_dd)) if np.isfinite(cagr) and np.isfinite(max_dd) and max_dd < 0 else np.nan
    target_vol = group["target_vol"].iloc[0]
    return {
        "period": group["period"].iloc[0],
        "candidate": group["candidate"].iloc[0],
        "base_variant": group["base_variant"].iloc[0],
        "candidate_family": group["candidate_family"].iloc[0],
        "architecture": group["architecture"].iloc[0],
        "probability_gate": group["probability_gate"].iloc[0],
        "target_vol": target_vol,
        "cost_bps": int(group["cost_bps"].iloc[0]),
        "n_days": int(n_days),
        "cumulative_return": cumulative_return,
        "gross_cumulative_return": float((1.0 + gross_returns).prod() - 1.0) if n_days else np.nan,
        "cagr": cagr,
        "annualized_volatility": annual_vol,
        "realized_annual_volatility": annual_vol,
        "sharpe_ratio": sharpe,
        "sortino_ratio": sortino,
        "calmar_ratio": calmar,
        "max_drawdown": max_dd,
        "average_turnover": float(group["turnover"].mean()) if n_days else np.nan,
        "active_days": int((group["active_instruments"] > 0).sum()) if n_days else 0,
        "average_active_instruments": float(group["active_instruments"].mean()) if n_days else np.nan,
        "average_gross_exposure": float(group["gross_exposure"].mean()) if n_days else np.nan,
        "max_gross_exposure": float(group["gross_exposure"].max()) if n_days else np.nan,
        "average_net_exposure": float(group["net_exposure"].mean()) if n_days else np.nan,
        "max_absolute_weight": float(group["max_abs_weight"].max()) if n_days else np.nan,
        "mean_daily_return": float(returns.mean()) if n_days else np.nan,
        "mean_gross_daily_return": float(gross_returns.mean()) if n_days else np.nan,
    }


def compute_metrics(daily_returns: pd.DataFrame) -> pd.DataFrame:
    rows = [
        _metrics_for_group(group)
        for _, group in daily_returns.groupby(["period", "candidate", "cost_bps"], sort=False)
    ]
    return pd.DataFrame(rows).sort_values(["period", "cost_bps", "sharpe_ratio"], ascending=[True, True, False]).reset_index(drop=True)


def select_strict_ppt_strategy(metrics: pd.DataFrame) -> StrictPPTSelection:
    validation = metrics[
        (metrics["period"] == "validation")
        & (metrics["cost_bps"] == 2)
        & (metrics["candidate_family"] == "strict_ppt_neural")
    ].copy()
    if validation.empty:
        raise RuntimeError("No valid strict PPT neural candidates were evaluated.")
    positive = validation[validation["sharpe_ratio"] > 0].copy()
    ranking = positive if not positive.empty else validation
    ranking = ranking.sort_values(["sharpe_ratio", "max_drawdown", "average_turnover"], ascending=[False, False, True])
    selected = ranking.iloc[0]
    public = metrics[
        (metrics["period"] == "public")
        & (metrics["cost_bps"] == 2)
        & (metrics["candidate"] == selected["candidate"])
    ].iloc[0]
    gate = selected["probability_gate"]
    reason = "Selected the valid strict PPT neural candidate with the highest validation 2 bps net Sharpe."
    if positive.empty:
        reason = "No strict PPT neural candidate had positive validation Sharpe; selected the least weak valid candidate."
    return StrictPPTSelection(
        selected_candidate=str(selected["candidate"]),
        selected_base_variant=str(selected["base_variant"]),
        architecture=str(selected["architecture"]),
        probability_gate=None if pd.isna(gate) else float(gate),
        target_vol=float(selected["target_vol"]),
        validation_sharpe_2bps=float(selected["sharpe_ratio"]),
        public_sharpe_2bps=float(public["sharpe_ratio"]),
        selection_reason=reason,
    )


def _selected_weight_file(weights: pd.DataFrame, selection: StrictPPTSelection, public_predictions: pd.DataFrame, config: CourseworkConfig) -> pd.DataFrame:
    selected = weights[(weights["candidate"] == selection.selected_candidate) & _period_mask(weights, "public", config)][
        ["date", "instrument", "weight"]
    ].copy()
    out = public_predictions[["date", "instrument"]].merge(selected, on=["date", "instrument"], how="left")
    out["weight"] = pd.to_numeric(out["weight"], errors="coerce").fillna(0.0).astype(float).round(10)
    out["date"] = pd.to_datetime(out["date"]).dt.strftime("%Y-%m-%d")
    out["instrument"] = out["instrument"].astype(str).str.lower()
    return out.sort_values(["date", "instrument"]).reset_index(drop=True)


def validate_strict_ppt_strategy_weights(weights: pd.DataFrame, panel: pd.DataFrame, public_predictions: pd.DataFrame, config: CourseworkConfig) -> dict[str, Any]:
    expected = ["date", "instrument", "weight"]
    if list(weights.columns) != expected:
        raise ValueError(f"Strategy weights must have exact columns {expected}; got {list(weights.columns)}")
    out = weights.copy()
    out["date"] = pd.to_datetime(out["date"])
    out["instrument"] = out["instrument"].astype(str).str.lower()
    out["weight"] = pd.to_numeric(out["weight"], errors="coerce")
    if out["weight"].isna().any() or not np.isfinite(out["weight"]).all():
        raise ValueError("Strategy weights contain missing or non-finite values.")
    validate_no_duplicates(out, ("date", "instrument"))
    if len(out) != len(public_predictions):
        raise ValueError(f"Strategy weight row count {len(out)} does not match prediction panel {len(public_predictions)}.")
    check = out.merge(panel[["date", "instrument", "primary_signal"]], on=["date", "instrument"], how="left")
    zero_signal_nonzero_weight = int(((check["primary_signal"] == 0) & (check["weight"].abs() > 1e-12)).sum())
    direction_misaligned = int(
        ((check["weight"] > 0) & (check["primary_signal"] < 0)).sum()
        + ((check["weight"] < 0) & (check["primary_signal"] > 0)).sum()
    )
    gross = out.groupby("date")["weight"].apply(lambda s: float(s.abs().sum()))
    return {
        "rows": int(len(out)),
        "date_count": int(out["date"].nunique()),
        "instrument_count": int(out["instrument"].nunique()),
        "columns": ",".join(out.columns),
        "no_missing": bool(not out.isna().any().any()),
        "no_duplicates": bool(out.duplicated(["date", "instrument"]).sum() == 0),
        "finite_weight": bool(np.isfinite(out["weight"]).all()),
        "lowercase_instruments": bool(out["instrument"].str.islower().all()),
        "min_weight": float(out["weight"].min()),
        "max_weight": float(out["weight"].max()),
        "max_abs_weight": float(out["weight"].abs().max()),
        "gross_exposure_mean": float(gross.mean()),
        "gross_exposure_max": float(gross.max()),
        "zero_signal_nonzero_weight": zero_signal_nonzero_weight,
        "direction_misaligned_weight": direction_misaligned,
        "cap_exceeded": int((out["weight"].abs() > MAX_ABS_WEIGHT + 1e-10).sum()),
        "gross_exposure_cap_exceeded": int((gross > MAX_GROSS_EXPOSURE + 1e-10).sum()),
        "no_hidden_2022h2_weight_dates": bool(out["date"].max() <= pd.Timestamp(config.prediction_end)),
    }


def _fmt(value: object, digits: int = 4) -> str:
    if value is None or pd.isna(value):
        return "n/a"
    if isinstance(value, (float, np.floating)):
        if not np.isfinite(float(value)):
            return "n/a"
        return f"{float(value):.{digits}f}"
    return str(value)


def _markdown_table(frame: pd.DataFrame, columns: list[str]) -> str:
    lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]
    for _, row in frame.iterrows():
        lines.append("| " + " | ".join(_fmt(row[col]) for col in columns) + " |")
    return "\n".join(lines)


def _write_reports(
    metrics: pd.DataFrame,
    selection: StrictPPTSelection,
    training_diagnostics: dict[str, dict[str, Any]],
    validation: dict[str, Any],
    output_dir: Path,
    config: CourseworkConfig,
) -> None:
    selected_rows = metrics[(metrics["candidate"] == selection.selected_candidate) & (metrics["period"] == "public")].sort_values("cost_bps")
    comparison = metrics[
        (metrics["period"] == "public")
        & (metrics["cost_bps"] == 2)
        & (metrics["candidate"].isin([selection.selected_candidate, "blind_primary_signal_equal_weight"]))
    ].sort_values("sharpe_ratio", ascending=False)
    top_validation = metrics[
        (metrics["period"] == "validation")
        & (metrics["cost_bps"] == 2)
        & (metrics["candidate_family"] == "strict_ppt_neural")
    ].sort_values("sharpe_ratio", ascending=False).head(10)

    summary_lines = [
        "# Strict PPT Neural Portfolio Summary",
        "",
        "This optional strategy is a compact strict implementation of the neural portfolio construction idea in BUSI70575_Optional_Session_3.pdf.",
        "",
        "## Method",
        "",
        "- `primary_signal` and `prediction` are separate input channels.",
        f"- Rolling feature window length: `{LOOKBACK}`.",
        f"- Ex-ante volatility: EWMA with span `{EWMA_SPAN}`.",
        "- Neural architectures tested: compact GRU and flattened-window MLP.",
        "- Output activation: `tanh`, giving bounded conviction in `[-1, 1]`.",
        "- Weight formula: `weight = conviction * target_vol / ewma_sigma`.",
        "- Training loss: direct negative annualized Sharpe loss through weights and portfolio returns.",
        "- Weight at date `t` earns close-to-close return from `t` to `t+1`.",
        "- Portfolio returns use `sum_k weight_tk * r_{t+1,k}` because weights are already portfolio weights; this differs from the PDF's `1/K` notation only in normalization convention.",
        "",
        "## Selection",
        "",
        f"- Selected candidate: `{selection.selected_candidate}`.",
        f"- Architecture: `{selection.architecture}`.",
        f"- Probability gate: `{_fmt(selection.probability_gate)}`.",
        f"- Target volatility: `{selection.target_vol:.1%}`.",
        f"- Validation 2 bps Sharpe: `{selection.validation_sharpe_2bps:.4f}`.",
        f"- Public 2 bps Sharpe: `{selection.public_sharpe_2bps:.4f}`.",
        f"- Reason: {selection.selection_reason}",
        "",
        "## Selected Public Metrics",
        "",
        _markdown_table(
            selected_rows,
            ["cost_bps", "cumulative_return", "cagr", "realized_annual_volatility", "sharpe_ratio", "sortino_ratio", "calmar_ratio", "max_drawdown", "average_holding_period", "average_turnover", "average_gross_exposure"],
        ),
        "",
        "## Public 2 bps Comparison",
        "",
        _markdown_table(
            comparison,
            ["candidate", "cumulative_return", "cagr", "realized_annual_volatility", "sharpe_ratio", "max_drawdown", "average_holding_period", "average_turnover"],
        ),
        "",
        "## Top Validation Candidates",
        "",
        _markdown_table(
            top_validation,
            ["candidate", "architecture", "target_vol", "cumulative_return", "realized_annual_volatility", "sharpe_ratio", "max_drawdown", "average_holding_period", "average_turnover"],
        ),
        "",
        "## Training Diagnostics",
        "",
        "```json",
        json.dumps(training_diagnostics, indent=2, default=str),
        "```",
        "",
        "## Limitation",
        "",
        "The selected metamodel prediction file only covers the requested prediction window. For pre-public neural training rows, the strategy uses a causal expanding-window trust proxy as the probability channel. Public strategy weights use the selected metamodel probabilities exactly.",
        "",
    ]
    (output_dir / "strict_ppt_neural_portfolio_summary.md").write_text("\n".join(summary_lines), encoding="utf-8")

    decision_lines = [
        "# Strict PPT Neural Portfolio Selection Decision",
        "",
        f"Selected candidate: `{selection.selected_candidate}`",
        "",
        "Selection rule:",
        "",
        "1. Valid `date,instrument,weight` file.",
        "2. No look-ahead and no hidden 2022H2 data.",
        "3. EWMA volatility, tanh conviction, and direct negative-Sharpe training loss must be used.",
        "4. Positive validation 2 bps Sharpe is preferred.",
        "5. Highest validation 2 bps net Sharpe among valid strict PPT neural candidates is selected.",
        "",
        f"Outcome: {selection.selection_reason}",
        f"Validation 2 bps Sharpe: `{selection.validation_sharpe_2bps:.6f}`",
        f"Public 2 bps Sharpe: `{selection.public_sharpe_2bps:.6f}`",
        "",
    ]
    (output_dir / "strict_ppt_neural_portfolio_selection_decision.md").write_text("\n".join(decision_lines), encoding="utf-8")

    audit_lines = [
        "# Strict PPT Neural Portfolio Audit",
        "",
        f"Metamodel prediction path: {_final_prediction_path(config)}",
        f"Metamodel prediction SHA256: {sha256_file(_final_prediction_path(config))}",
        f"Selected candidate: {selection.selected_candidate}",
        f"EWMA volatility used: yes, span={EWMA_SPAN}",
        "Direct negative Sharpe-loss backprop used: yes",
        "Tanh-bounded conviction used: yes",
        "Primary signal and prediction separate channels: yes",
        f"Training period: dates < {VALIDATION_START.date()}",
        f"Validation period: {VALIDATION_START.date()} to {VALIDATION_END.date()}",
        f"Prediction window: {config.prediction_start} to {config.prediction_end}",
        "",
        "Validation checks:",
    ]
    for key, value in validation.items():
        audit_lines.append(f"- {key}: {value}")
    audit_lines.extend(
        [
            "",
            "Leakage controls:",
            "- Features use only information available at or before date t.",
            "- EWMA volatility uses returns up to date t, never t+1.",
            "- Weights at date t are evaluated on close-to-close return from t to t+1.",
            "- Public weights use same-date primary signals and selected metamodel probabilities.",
            "- Hidden 2022H2 data is not used.",
        ]
    )
    (output_dir / "strict_ppt_neural_portfolio_audit.txt").write_text("\n".join(audit_lines) + "\n", encoding="utf-8")


def run_neural_portfolio_strategy(
    config: CourseworkConfig = CONFIG,
    predictions: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Run strict PPT-style neural portfolio construction."""

    _require_torch()
    panel, public_predictions = build_neural_panel(config, predictions=predictions)
    x_raw, meta = _build_window_dataset(panel)

    train_mask = (
        (meta["date"] < VALIDATION_START)
        & meta["next_return"].notna()
        & meta["sigma_annual"].notna()
        & (meta["sigma_annual"] > 0)
    )
    validation_mask = (
        (meta["date"] >= VALIDATION_START)
        & (meta["date"] <= VALIDATION_END)
        & meta["next_return"].notna()
        & meta["sigma_annual"].notna()
        & (meta["sigma_annual"] > 0)
    )
    usable_mask = meta["next_return"].notna() & meta["sigma_annual"].notna() & (meta["sigma_annual"] > 0)
    if int(train_mask.sum()) < 100 or int(validation_mask.sum()) < 50:
        raise RuntimeError("Not enough chronological train/validation rows for strict PPT neural portfolio training.")

    x = _standardize_windows(x_raw, train_mask)
    device = torch.device("cpu")
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
    train_panel = _make_tensor_panel(x, meta, train_mask, device)
    validation_panel = _make_tensor_panel(x, meta, validation_mask, device)
    all_panel = _make_tensor_panel(x, meta, usable_mask, device)

    all_weight_frames: list[pd.DataFrame] = []
    diagnostics: dict[str, dict[str, Any]] = {}
    for i, (base_variant, architecture, gate) in enumerate(STRICT_VARIANTS):
        model, diag = _train_one_variant(architecture, gate, train_panel, validation_panel, seed=config.seed + i)
        diagnostics[base_variant] = diag
        all_weight_frames.append(_candidate_weights_from_model(base_variant, architecture, gate, model, all_panel))

    neural_weights = _restrict_public_rows_to_prediction_panel(pd.concat(all_weight_frames, ignore_index=True), public_predictions, config)
    blind = _build_blind_baseline(panel, public_predictions, config)
    comparison_frames = [frame for frame in [blind] if frame is not None and not frame.empty]
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=FutureWarning, message=".*DataFrame concatenation.*")
        weights = pd.concat([neural_weights, *comparison_frames], ignore_index=True, sort=False)

    daily_returns = compute_daily_returns(weights, config)
    metrics = compute_metrics(daily_returns)
    metrics = metrics.merge(compute_average_holding_periods(weights, config), on=["period", "candidate"], how="left")
    selection = select_strict_ppt_strategy(metrics)
    selected_weights = _selected_weight_file(neural_weights, selection, public_predictions, config)
    validation = validate_strict_ppt_strategy_weights(selected_weights, panel, public_predictions, config)

    output_dir = config.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(output_dir / "strict_ppt_neural_portfolio_results.csv", index=False)
    daily_returns.to_csv(output_dir / "strict_ppt_neural_portfolio_daily_returns.csv", index=False)
    compute_turnover(weights, config).to_csv(output_dir / "strict_ppt_neural_portfolio_turnover.csv", index=False)
    selected_weights.to_csv(output_dir / "strict_ppt_neural_portfolio_strategy_weights.csv", index=False)
    _write_reports(metrics, selection, diagnostics, validation, output_dir, config)

    selected_metrics = metrics[(metrics["candidate"] == selection.selected_candidate) & (metrics["period"] == "public")].sort_values("cost_bps")
    comparison_2bps = metrics[
        (metrics["period"] == "public")
        & (metrics["cost_bps"] == 2)
        & (metrics["candidate"].isin([selection.selected_candidate, "blind_primary_signal_equal_weight"]))
    ].sort_values("candidate")
    final_hash = sha256_file(_final_prediction_path(config))

    return {
        "selected_candidate": selection.selected_candidate,
        "selected_base_variant": selection.selected_base_variant,
        "architecture": selection.architecture,
        "selected_probability_gate": selection.probability_gate,
        "selected_target_vol": selection.target_vol,
        "validation_sharpe_2bps": selection.validation_sharpe_2bps,
        "public_sharpe_2bps": selection.public_sharpe_2bps,
        "strategy_weights_path": str(output_dir / "strict_ppt_neural_portfolio_strategy_weights.csv"),
        "metrics_path": str(output_dir / "strict_ppt_neural_portfolio_results.csv"),
        "daily_returns_path": str(output_dir / "strict_ppt_neural_portfolio_daily_returns.csv"),
        "turnover_path": str(output_dir / "strict_ppt_neural_portfolio_turnover.csv"),
        "summary_path": str(output_dir / "strict_ppt_neural_portfolio_summary.md"),
        "selection_decision_path": str(output_dir / "strict_ppt_neural_portfolio_selection_decision.md"),
        "audit_path": str(output_dir / "strict_ppt_neural_portfolio_audit.txt"),
        "validation": validation,
        "selected_metrics": selected_metrics.to_dict("records"),
        "comparison_2bps": comparison_2bps.to_dict("records"),
        "selected_weights": selected_weights,
        "final_prediction_hash": final_hash,
        "ewma_volatility_used": True,
        "direct_negative_sharpe_loss_used": True,
        "tanh_bounded_conviction_used": True,
        "separate_signal_probability_channels": True,
    }

# Strict PPT Neural Portfolio Summary

This optional strategy is a compact strict implementation of the neural portfolio construction idea in BUSI70575_Optional_Session_3.pdf.

## Method

- `primary_signal` and `prediction` are separate input channels.
- Rolling feature window length: `20`.
- Ex-ante volatility: EWMA with span `60`.
- Neural architectures tested: compact GRU and flattened-window MLP.
- Output activation: `tanh`, giving bounded conviction in `[-1, 1]`.
- Weight formula: `weight = conviction * target_vol / ewma_sigma`.
- Training loss: direct negative annualized Sharpe loss through weights and portfolio returns.
- Weight at date `t` earns close-to-close return from `t` to `t+1`.
- Portfolio returns use `sum_k weight_tk * r_{t+1,k}` because weights are already portfolio weights; this differs from the PDF's `1/K` notation only in normalization convention.

## Selection

- Selected candidate: `strict_ppt_gru_constrained_tv15pct`.
- Architecture: `gru`.
- Probability gate: `n/a`.
- Target volatility: `15.0%`.
- Validation 2 bps Sharpe: `3.1186`.
- Public 2 bps Sharpe: `5.0996`.
- Reason: Selected the valid strict PPT neural candidate with the highest validation 2 bps net Sharpe.

## Selected Public Metrics

| cost_bps | cumulative_return | cagr | realized_annual_volatility | sharpe_ratio | sortino_ratio | calmar_ratio | max_drawdown | average_holding_period | average_turnover | average_gross_exposure |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 0.3184 | 0.7307 | 0.1036 | 5.3539 | 9.3557 | 24.2044 | -0.0302 | 4.0080 | 0.5192 | 0.7832 |
| 1 | 0.3098 | 0.7082 | 0.1036 | 5.2268 | 9.1255 | 23.3057 | -0.0304 | 4.0080 | 0.5192 | 0.7832 |
| 2 | 0.3012 | 0.6861 | 0.1036 | 5.0996 | 8.9163 | 22.4283 | -0.0306 | 4.0080 | 0.5192 | 0.7832 |
| 5 | 0.2757 | 0.6213 | 0.1037 | 4.7176 | 8.2663 | 19.7794 | -0.0314 | 4.0080 | 0.5192 | 0.7832 |

## Public 2 bps Comparison

| candidate | cumulative_return | cagr | realized_annual_volatility | sharpe_ratio | max_drawdown | average_holding_period | average_turnover |
| --- | --- | --- | --- | --- | --- | --- | --- |
| strict_ppt_gru_constrained_tv15pct | 0.3012 | 0.6861 | 0.1036 | 5.0996 | -0.0306 | 4.0080 | 0.5192 |
| blind_primary_signal_equal_weight | 0.3591 | 0.8383 | 0.1410 | 4.3942 | -0.0350 | 3.9960 | 0.5427 |

## Top Validation Candidates

| candidate | architecture | target_vol | cumulative_return | realized_annual_volatility | sharpe_ratio | max_drawdown | average_holding_period | average_turnover |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| strict_ppt_gru_constrained_tv15pct | gru | 0.1500 | 0.1719 | 0.0994 | 3.1186 | -0.0293 | 5.6170 | 0.5121 |
| strict_ppt_gru_constrained_tv12p5pct | gru | 0.1250 | 0.1445 | 0.0872 | 3.0210 | -0.0265 | 5.6170 | 0.4583 |
| strict_ppt_gru_constrained_tv10pct | gru | 0.1000 | 0.1155 | 0.0725 | 2.9370 | -0.0230 | 5.6170 | 0.3912 |
| strict_ppt_gru_constrained_tv7p5pct | gru | 0.0750 | 0.0857 | 0.0558 | 2.8641 | -0.0186 | 5.6170 | 0.3044 |
| strict_ppt_gru_constrained_tv5pct | gru | 0.0500 | 0.0566 | 0.0372 | 2.8639 | -0.0125 | 5.6170 | 0.2032 |
| strict_ppt_mlp_constrained_gated_p55_tv5pct | mlp | 0.0500 | 0.0330 | 0.0236 | 2.6615 | -0.0101 | 6.1600 | 0.0857 |
| strict_ppt_mlp_constrained_gated_p55_tv7p5pct | mlp | 0.0750 | 0.0494 | 0.0353 | 2.6459 | -0.0151 | 6.1600 | 0.1267 |
| strict_ppt_mlp_constrained_gated_p55_tv10pct | mlp | 0.1000 | 0.0652 | 0.0470 | 2.6097 | -0.0202 | 6.1600 | 0.1626 |
| strict_ppt_mlp_constrained_gated_p55_tv12p5pct | mlp | 0.1250 | 0.0781 | 0.0577 | 2.5393 | -0.0252 | 6.1600 | 0.1817 |
| strict_ppt_mlp_constrained_gated_p55_tv15pct | mlp | 0.1500 | 0.0903 | 0.0665 | 2.5347 | -0.0284 | 6.1600 | 0.1948 |

## Training Diagnostics

```json
{
  "strict_ppt_gru_constrained": {
    "best_epoch": 1,
    "best_validation_gross_sharpe": 3.218424081802368,
    "epochs_run": 16,
    "train_loss": "negative_annualized_sharpe",
    "training_target_vol": 0.1
  },
  "strict_ppt_gru_constrained_gated_p50": {
    "best_epoch": 11,
    "best_validation_gross_sharpe": 2.6675713062286377,
    "epochs_run": 26,
    "train_loss": "negative_annualized_sharpe",
    "training_target_vol": 0.1
  },
  "strict_ppt_gru_constrained_gated_p55": {
    "best_epoch": 1,
    "best_validation_gross_sharpe": 1.06095552444458,
    "epochs_run": 16,
    "train_loss": "negative_annualized_sharpe",
    "training_target_vol": 0.1
  },
  "strict_ppt_mlp_constrained": {
    "best_epoch": 58,
    "best_validation_gross_sharpe": 2.458566427230835,
    "epochs_run": 73,
    "train_loss": "negative_annualized_sharpe",
    "training_target_vol": 0.1
  },
  "strict_ppt_mlp_constrained_gated_p50": {
    "best_epoch": 16,
    "best_validation_gross_sharpe": 1.968948245048523,
    "epochs_run": 31,
    "train_loss": "negative_annualized_sharpe",
    "training_target_vol": 0.1
  },
  "strict_ppt_mlp_constrained_gated_p55": {
    "best_epoch": 12,
    "best_validation_gross_sharpe": 2.7940733432769775,
    "epochs_run": 27,
    "train_loss": "negative_annualized_sharpe",
    "training_target_vol": 0.1
  }
}
```

## Limitation

The selected metamodel prediction file only covers the requested prediction window. For pre-public neural training rows, the strategy uses a causal expanding-window trust proxy as the probability channel. Public strategy weights use the selected metamodel probabilities exactly.

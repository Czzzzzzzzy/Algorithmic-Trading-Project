# Strict PPT Neural Portfolio Selection Decision

Selected candidate: `strict_ppt_gru_constrained_tv15pct`

Selection rule:

1. Valid `date,instrument,weight` file.
2. No look-ahead and no hidden 2022H2 data.
3. EWMA volatility, tanh conviction, and direct negative-Sharpe training loss must be used.
4. Positive validation 2 bps Sharpe is preferred.
5. Highest validation 2 bps net Sharpe among valid strict PPT neural candidates is selected.

Outcome: Selected the valid strict PPT neural candidate with the highest validation 2 bps net Sharpe.
Validation 2 bps Sharpe: `3.118621`
Public 2 bps Sharpe: `5.099641`

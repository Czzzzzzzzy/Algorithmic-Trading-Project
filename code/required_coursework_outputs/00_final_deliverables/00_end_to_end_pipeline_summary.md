# End-to-End Coursework Pipeline Summary

Prediction window: `2022-01-01` to `2022-06-30`.
Instruments covered: `11` across equity index, energy, and metals.
HMM features enabled: `True`.

## Required Deliverables

- `metamodel_predictions.csv`: `1408` rows, SHA256 `94a2f1f93b3aacb8c597a76a3c19d4e4b93006eb65568116b8e8c8c7d91977f4`.
- `strategy_weights.csv`: `1408` rows.

## Model Choice

- Selected metamodel: `logistic_mlp_50_50_blend` from `selected 50/50 blend`.
- Mean public-window AUC: `0.583`; mean F1: `0.626`.
- Mean final evaluation AUC/F1: `0.583` / `0.630`.
- Blind baseline mean AUC: `0.500`.

## Main Section Outputs

- Feature engineering: `01_feature_engineering_summary.csv`, `01_feature_inventory.csv`.
- Labeling: `02_triple_barrier_summary.csv`, `02_labeling_by_instrument.csv`.
- Model comparison: `03_model_family_comparison.csv`, `03_ranked_model_candidates.csv`.
- Cluster importance: `cluster_importance.csv`, `04_cluster_importance_summary.csv`.
- Evaluation: `05_model_evaluation_by_instrument.csv`, `05_confusion_matrix_by_instrument.csv`, `05_selected_threshold_analysis.csv`.
- Optional strategy: `06_strategy_backtest_selected.csv`, `strict_ppt_neural_portfolio_results.csv`.

## Artifact Manifest

- `root_metamodel_predictions`: `/Users/ziyunjameschen/Downloads/IC_本地/algorithmic trading/Final_Submission_Package_6:1/metamodel_predictions.csv`, rows `1408.0`.
- `root_strategy_weights`: `/Users/ziyunjameschen/Downloads/IC_本地/algorithmic trading/Final_Submission_Package_6:1/strategy_weights.csv`, rows `1408.0`.
- `output_metamodel_predictions`: `/Users/ziyunjameschen/Downloads/IC_本地/algorithmic trading/Final_Submission_Package_6:1/code/outputs/metamodel_predictions.csv`, rows `1408.0`.
- `engineered_feature_matrix`: `/Users/ziyunjameschen/Downloads/IC_本地/algorithmic trading/Final_Submission_Package_6:1/code/outputs/engineered_feature_matrix.csv`, rows `7095.0`.
- `labeled_feature_matrix`: `/Users/ziyunjameschen/Downloads/IC_本地/algorithmic trading/Final_Submission_Package_6:1/code/outputs/labeled_feature_matrix.csv`, rows `7095.0`.
- `model_comparison`: `/Users/ziyunjameschen/Downloads/IC_本地/algorithmic trading/Final_Submission_Package_6:1/code/outputs/model_comparison.csv`, rows `760.0`.
- `evaluation_summary`: `/Users/ziyunjameschen/Downloads/IC_本地/algorithmic trading/Final_Submission_Package_6:1/code/outputs/evaluation_summary.csv`, rows `11.0`.
- `cluster_importance`: `/Users/ziyunjameschen/Downloads/IC_本地/algorithmic trading/Final_Submission_Package_6:1/code/outputs/cluster_importance.csv`, rows `371.0`.
- `strategy_results`: `/Users/ziyunjameschen/Downloads/IC_本地/algorithmic trading/Final_Submission_Package_6:1/code/outputs/strict_ppt_neural_portfolio_results.csv`, rows `4.0`.
- `01_feature_engineering_summary.csv`: `/Users/ziyunjameschen/Downloads/IC_本地/algorithmic trading/Final_Submission_Package_6:1/code/outputs/01_feature_engineering_summary.csv`.
- `01_feature_inventory.csv`: `/Users/ziyunjameschen/Downloads/IC_本地/algorithmic trading/Final_Submission_Package_6:1/code/outputs/01_feature_inventory.csv`.
- `02_triple_barrier_summary.csv`: `/Users/ziyunjameschen/Downloads/IC_本地/algorithmic trading/Final_Submission_Package_6:1/code/outputs/02_triple_barrier_summary.csv`.
- `02_labeling_by_instrument.csv`: `/Users/ziyunjameschen/Downloads/IC_本地/algorithmic trading/Final_Submission_Package_6:1/code/outputs/02_labeling_by_instrument.csv`.
- `03_model_family_comparison.csv`: `/Users/ziyunjameschen/Downloads/IC_本地/algorithmic trading/Final_Submission_Package_6:1/code/outputs/03_model_family_comparison.csv`.
- `03_ranked_model_candidates.csv`: `/Users/ziyunjameschen/Downloads/IC_本地/algorithmic trading/Final_Submission_Package_6:1/code/outputs/03_ranked_model_candidates.csv`.
- `03_model_selection_decision.md`: `/Users/ziyunjameschen/Downloads/IC_本地/algorithmic trading/Final_Submission_Package_6:1/code/outputs/03_model_selection_decision.md`.
- `04_cluster_importance_summary.csv`: `/Users/ziyunjameschen/Downloads/IC_本地/algorithmic trading/Final_Submission_Package_6:1/code/outputs/04_cluster_importance_summary.csv`.
- `05_model_evaluation_by_instrument.csv`: `/Users/ziyunjameschen/Downloads/IC_本地/algorithmic trading/Final_Submission_Package_6:1/code/outputs/05_model_evaluation_by_instrument.csv`.
- `05_confusion_matrix_by_instrument.csv`: `/Users/ziyunjameschen/Downloads/IC_本地/algorithmic trading/Final_Submission_Package_6:1/code/outputs/05_confusion_matrix_by_instrument.csv`.
- `05_selected_threshold_analysis.csv`: `/Users/ziyunjameschen/Downloads/IC_本地/algorithmic trading/Final_Submission_Package_6:1/code/outputs/05_selected_threshold_analysis.csv`.
- `06_strategy_backtest_selected.csv`: `/Users/ziyunjameschen/Downloads/IC_本地/algorithmic trading/Final_Submission_Package_6:1/code/outputs/06_strategy_backtest_selected.csv`.
- `06_strategy_2bps_comparison.csv`: `/Users/ziyunjameschen/Downloads/IC_本地/algorithmic trading/Final_Submission_Package_6:1/code/outputs/06_strategy_2bps_comparison.csv`.
- `06_strategy_weights_preview.csv`: `/Users/ziyunjameschen/Downloads/IC_本地/algorithmic trading/Final_Submission_Package_6:1/code/outputs/06_strategy_weights_preview.csv`.
- `00_coursework_marking_map.csv`: `/Users/ziyunjameschen/Downloads/IC_本地/algorithmic trading/Final_Submission_Package_6:1/code/outputs/00_coursework_marking_map.csv`.

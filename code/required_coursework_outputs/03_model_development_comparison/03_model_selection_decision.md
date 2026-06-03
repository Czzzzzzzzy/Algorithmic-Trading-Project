# Model Development and Selection

Selected model: `logistic_mlp_50_50_blend` in experiment `selected 50/50 blend`.
Public-window mean ROC AUC: `0.583`; mean F1: `0.626`.

The comparison covers Logistic Regression as the linear model, Random Forest/Extra Trees/HistGradientBoosting/AdaBoost as tree-based or boosting models, and an MLP as the neural network model.

The final 50/50 Logistic + signal-history MLP blend is selected because it gives the strongest average public-window AUC while staying simple. AUC is the main selection metric because the blind baseline takes nearly every non-zero primary signal and can look strong on recall/F1 without ranking signal quality.

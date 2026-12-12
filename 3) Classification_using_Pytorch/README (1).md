# Customer Churn Prediction with PyTorch

A beginner-friendly, end-to-end **binary classification** project in PyTorch. The model predicts whether a telecom customer will leave (churn) from their account, service and billing details.

## Results (test set, 1,409 customers)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic regression (baseline) | 0.789 | 0.619 | 0.529 | 0.571 | 0.833 |
| PyTorch neural network | 0.789 | 0.635 | 0.479 | 0.546 | 0.832 |
| Neural network, tuned threshold (0.29) | 0.763 | 0.538 | 0.759 | 0.630 | 0.832 |

Lowering the decision threshold, chosen on the validation set, lets the model catch **76% of churners instead of 48%**. On this small tabular dataset the neural network matches logistic regression, which is why the project trains a baseline first.

## What the notebook covers

1. Loading and exploring the data (class balance, churn by contract, tenure)
2. Cleaning (fixing `TotalCharges`, which is stored as text, and handling new customers)
3. Train / validation / test split with no data leakage
4. Preprocessing: one-hot encoding and standard scaling with `ColumnTransformer`
5. Tensors and `DataLoader`s
6. A neural network built with `nn.Module` (ReLU and dropout)
7. A training loop with validation and early stopping
8. Evaluation: accuracy, precision, recall, F1, ROC-AUC, confusion matrix and ROC curve
9. Decision-threshold tuning for an imbalanced target
10. Predicting churn for a new customer, plus saving and reloading the model

## Dataset

**Telco Customer Churn** (IBM sample data): 7,043 customers, 20 features, target `Churn` (Yes/No, 26.5% Yes).

- Kaggle: https://www.kaggle.com/datasets/blastchar/telco-customer-churn
- Direct CSV: https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv

The notebook downloads the CSV automatically to `data/Telco-Customer-Churn.csv` on its first run.

## How to run

```bash
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>
pip install -r requirements.txt
jupyter notebook churn_prediction_pytorch.ipynb
```

The whole notebook runs on a CPU in under a minute. It also runs on Google Colab without any changes.

## Project structure

```
.
├── churn_prediction_pytorch.ipynb   # the full project
├── requirements.txt
├── README.md
├── data/                            # created automatically (dataset)
└── models/                          # created automatically (saved model + preprocessor)
```

## Next steps

- Handle class imbalance with `BCEWithLogitsLoss(pos_weight=...)`
- Add a learning-rate scheduler and tune hyperparameters
- Compare with XGBoost or LightGBM
- Use learned embeddings for the categorical features
- Explain predictions with SHAP

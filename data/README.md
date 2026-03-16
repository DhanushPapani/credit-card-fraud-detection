# Data Directory

## Structure

```
data/
├── raw/
│   └── creditcard.csv    ← Place dataset here (not tracked by git)
└── processed/            ← Auto-generated after running train.py
    ├── X_train.csv
    ├── X_test.csv
    ├── y_train.csv
    └── y_test.csv
```

## Dataset Download

Download `creditcard.csv` from Kaggle:
👉 https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

Place the file in `data/raw/creditcard.csv`.

## Dataset Details

- **Source**: ULB Machine Learning Group
- **Size**: ~150 MB (284,807 transactions)
- **Features**: V1–V28 (PCA-transformed), Time, Amount, Class
- **Target**: Class (0 = Legitimate, 1 = Fraud)
- **Imbalance**: ~0.17% fraud rate

> The raw dataset is not tracked by git (see .gitignore) due to its size and licensing.

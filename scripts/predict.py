# scripts/predict.py
import sys, pandas as pd
from joblib import load
from pathlib import Path

model = load(Path("reports/best_model.joblib"))
df = pd.read_csv(sys.argv[1])  # CSV with same columns as training (without Class)
proba = model.predict_proba(df)[:,1]
pred  = (proba >= 0.5).astype(int)  # or load threshold from metrics json
out = df.assign(fraud_proba=proba, fraud_pred=pred)
out.to_csv(sys.argv[2], index=False)
print(f"Saved predictions to {sys.argv[2]}")

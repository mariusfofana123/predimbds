from pathlib import Path

import joblib
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression

X, y = load_iris(return_X_y=True)
model = LogisticRegression(max_iter=500).fit(X, y)
Path("model").mkdir(exist_ok=True)
joblib.dump(model, "model/model.joblib")
print(f"Précision (entraînement): {model.score(X, y):.3f}")

import time, json, yaml, joblib, pandas as pd
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score

with open("params.yaml") as f:
    P = yaml.safe_load(f)
M = P["model"]

DATA = Path("data/processed")
MODEL_DIR = Path("models"); MODEL_DIR.mkdir(exist_ok=True)

X_train = pd.read_csv(DATA / "X_train_v1.csv").values
y_train = pd.read_csv(DATA / "y_train_v1.csv").squeeze("columns").values
X_test  = pd.read_csv(DATA / "X_test_v1.csv").values
y_test  = pd.read_csv(DATA / "y_test_v1.csv").squeeze("columns").values

clf = RandomForestClassifier(**M)
start = time.monotonic(); clf.fit(X_train, y_train)
train_time = round(time.monotonic() - start, 2)

y_pred = clf.predict(X_test)
report = classification_report(y_test, y_pred, output_dict=True)
acc = accuracy_score(y_test, y_pred)

joblib.dump(clf, MODEL_DIR / "model.pkl")

metrics = {
    "accuracy": acc,
    "train_time_sec": train_time,
    "precision_weighted": report["weighted avg"]["precision"],
    "recall_weighted": report["weighted avg"]["recall"],
    "f1_weighted": report["weighted avg"]["f1-score"]
}
with open("metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)
print(f"✅ model trained in {train_time}s, accuracy={acc:.3f}")

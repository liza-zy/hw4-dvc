import pandas as pd, yaml
from imblearn.over_sampling import RandomOverSampler
from sklearn.preprocessing import OrdinalEncoder
from sklearn.model_selection import train_test_split
from pathlib import Path

with open("params.yaml") as f:
    P = yaml.safe_load(f)

features = pd.read_csv("data/features.csv")
targets = pd.read_csv("data/targets.csv").squeeze("columns")

X_bal, y_bal = RandomOverSampler(sampling_strategy=P["sampler"]["strategy"],
                                 random_state=P["split"]["random_state"]).fit_resample(features, targets)

oe = OrdinalEncoder(handle_unknown=P["encoder"]["handle_unknown"],
                    unknown_value=P["encoder"]["unknown_value"])
X_enc = oe.fit_transform(X_bal)

X_train, X_test, y_train, y_test = train_test_split(X_enc, y_bal,
                                                    test_size=P["split"]["test_size"],
                                                    random_state=P["split"]["random_state"])

Path("data/processed").mkdir(parents=True, exist_ok=True)
pd.DataFrame(X_train).to_csv("data/processed/X_train_v1.csv", index=False)
pd.DataFrame(y_train).to_csv("data/processed/y_train_v1.csv", index=False)
pd.DataFrame(X_test ).to_csv("data/processed/X_test_v1.csv",  index=False)
pd.DataFrame(y_test ).to_csv("data/processed/y_test_v1.csv",  index=False)

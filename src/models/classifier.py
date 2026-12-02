"""Fault classification (which fault, given that something is wrong)."""
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier


def make_classifier(model_type: str = "xgboost"):
    if model_type == "xgboost":
        return XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            eval_metric="mlogloss",
            random_state=42,
        )
    return RandomForestClassifier(
        n_estimators=200, max_depth=10, random_state=42, n_jobs=-1
    )   

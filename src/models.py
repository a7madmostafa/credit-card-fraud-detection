"""
models.py - the models to train + the settings GridSearchCV will try.

Use it:  from models import MODELS  ->  MODELS["xgboost"]["model"], MODELS["xgboost"]["grid"]
"""

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from config import RANDOM_STATE

# key = the name we type in the terminal: --model random_forest
MODELS = {
    "logistic_regression": {
        "model": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),   # only LR needs scaling
        "grid": {"logisticregression__C": [0.01, 0.1, 1]},   # pipeline -> "step name__setting"
    },
    "decision_tree": {
        "model": DecisionTreeClassifier(random_state=RANDOM_STATE),
        "grid": {"max_depth": [4, 6, 8], "min_samples_leaf": [1, 10]},   # notebook 02: no depth limit -> overfit
    },
    "random_forest": {
        "model": RandomForestClassifier(n_jobs=-1, random_state=RANDOM_STATE),
        "grid": {"n_estimators": [100], "max_depth": [None, 10], "min_samples_leaf": [1, 5]},
    },
    "xgboost": {
        "model": XGBClassifier(n_jobs=-1, random_state=RANDOM_STATE),
        "grid": {"n_estimators": [300], "max_depth": [4, 6], "learning_rate": [0.05, 0.1]},
    },
}

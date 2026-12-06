import pickle
from pathlib import Path
from typing import Dict, Optional, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, roc_auc_score

FEATURE_COLS = [
    "hour_of_day",
    "hour_sin",
    "hour_cos",
    "er_util_pct",
    "icu_util_pct",
    "ward_util_pct",
    "doc_util_pct",
    "ct_util_pct",
    "er_queue_len",
    "icu_queue_len",
    "ward_queue_len",
    "arrival_rate_hr",
    "er_util_delta_30m",
    "er_queue_delta_30m",
    "arrivals_last_30m",
]


class HospitalCongestionPredictor:
    """LightGBM surrogate models predicting 2-hour-ahead ER utilization and overload risk."""

    def __init__(self):
        self.regressor = lgb.LGBMRegressor(
            n_estimators=220,
            learning_rate=0.05,
            num_leaves=31,
            random_state=42,
            verbose=-1,
        )
        self.classifier = lgb.LGBMClassifier(
            n_estimators=220,
            learning_rate=0.05,
            num_leaves=31,
            random_state=42,
            verbose=-1,
        )
        self.reg_evals_: Dict = {}
        self.cls_evals_: Dict = {}

    def fit(self, df_train: pd.DataFrame, df_val: Optional[pd.DataFrame] = None) -> None:
        X_train = df_train[FEATURE_COLS]
        y_reg_train = df_train["target_er_util_2h"]
        y_cls_train = df_train["target_overload_2h"]

        if df_val is not None:
            X_val = df_val[FEATURE_COLS]
            y_reg_val = df_val["target_er_util_2h"]
            y_cls_val = df_val["target_overload_2h"]

            self.regressor.fit(
                X_train,
                y_reg_train,
                eval_set=[(X_train, y_reg_train), (X_val, y_reg_val)],
                eval_names=["train", "validation"],
                eval_metric="rmse",
            )
            self.classifier.fit(
                X_train,
                y_cls_train,
                eval_set=[(X_train, y_cls_train), (X_val, y_cls_val)],
                eval_names=["train", "validation"],
                eval_metric="binary_logloss",
            )
            self.reg_evals_ = dict(self.regressor.evals_result_)
            self.cls_evals_ = dict(self.classifier.evals_result_)
        else:
            self.regressor.fit(X_train, y_reg_train)
            self.classifier.fit(X_train, y_cls_train)

    def predict(self, X: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        pred_util = np.clip(self.regressor.predict(X[FEATURE_COLS]), 0.0, 100.0)
        pred_prob = self.classifier.predict_proba(X[FEATURE_COLS])[:, 1]
        return pred_util, pred_prob

    def evaluate(self, df_test: pd.DataFrame) -> Dict[str, float]:
        pred_util, pred_prob = self.predict(df_test)
        y_reg = df_test["target_er_util_2h"].values
        y_cls = df_test["target_overload_2h"].values

        mae = float(mean_absolute_error(y_reg, pred_util))
        r2 = float(r2_score(y_reg, pred_util))
        auc = float(roc_auc_score(y_cls, pred_prob)) if len(np.unique(y_cls)) > 1 else 0.5
        return {"mae_pct": round(mae, 2), "r2_score": round(r2, 3), "roc_auc": round(auc, 3)}

    def save(self, path: str = "models/congestion_predictor.pkl") -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({"regressor": self.regressor, "classifier": self.classifier}, f)

    @classmethod
    def load(cls, path: str = "models/congestion_predictor.pkl") -> "HospitalCongestionPredictor":
        instance = cls()
        with open(path, "rb") as f:
            payload = pickle.load(f)
        instance.regressor = payload["regressor"]
        instance.classifier = payload["classifier"]
        return instance
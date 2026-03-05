from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from xgboost import XGBClassifier
import numpy as np
import logging

logger = logging.getLogger(__name__)

def train_models(preprocessor, X_train, y_train):
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            random_state=42
        ),
        "XGBoost": XGBClassifier(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=4,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            eval_metric="logloss",
            base_score=0.5
        )
    }

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    best_model = None
    best_score = 0
    best_name = ""

    for name, model in models.items():

        pipe = Pipeline([
            ("preprocessing", preprocessor),
            ("model", model)
        ])

        scores = cross_val_score(
            pipe,
            X_train,
            y_train,
            cv=skf,
            scoring="roc_auc",
            n_jobs=-1
        )

        mean_score = np.mean(scores)
        std_score = np.std(scores)

        logger.info(f"{name} ROC-AUC: {mean_score:.4f} (+/- {std_score:.4f})")

        if mean_score > best_score:
            best_score = mean_score
            best_model = pipe
            best_name = name

    best_model.fit(X_train, y_train)

    logger.info(f"Best model selected: {best_name}")

    return best_model, best_name, best_score
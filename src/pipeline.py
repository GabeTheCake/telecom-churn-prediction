import pandas as pd
from src.data import load_data
from src.preprocessing import preprocess
from src.modeling import train_models
from src.evaluation import evaluate
from src.report import generate_report
from src.logger_config import setup_logger
from src.interpretability import generate_shap_plots
from src.threshold import find_best_threshold
from src.business import simulate_retention
from sklearn.model_selection import train_test_split

def run_pipeline():
    logger = setup_logger()
    logger.info("Starting Churn Prediction Pipeline")

    df = load_data()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(0)

    X, y, preprocessor = preprocess(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    model, model_name, roc_score = train_models(
        preprocessor,
        X_train,
        y_train
    )

    probabilities = model.predict_proba(X_test)[:, 1]

    best_threshold, best_f1 = find_best_threshold(y_test, probabilities)

    evaluate(model, X_test, y_test, threshold=best_threshold)
    
    generate_shap_plots(model, X_train, X_test)

    simulation = simulate_retention(
        df.iloc[X_test.index],
        probabilities,
        best_threshold
    )

    generate_report(model_name, roc_score, best_threshold, best_f1, simulation)

    logger.info("Pipeline finished successfully")
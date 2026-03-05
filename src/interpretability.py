import shap
import matplotlib.pyplot as plt
import numpy as np
from src.config import OUTPUT_PATH

def generate_shap_plots(model, X_train, X_test):
    OUTPUT_PATH.mkdir(exist_ok=True)

    model_step = model.named_steps["model"]

    if model_step.__class__.__name__ not in ["RandomForestClassifier", "XGBClassifier"]:
        return

    preprocessor = model.named_steps["preprocessing"]

    X_train_transformed = preprocessor.transform(X_train)
    X_test_transformed = preprocessor.transform(X_test)

    num_features = preprocessor.transformers_[0][2]
    cat_features = preprocessor.transformers_[1][1].get_feature_names_out(
        preprocessor.transformers_[1][2]
    )

    feature_names = list(num_features) + list(cat_features)

    explainer = shap.TreeExplainer(model_step)
    shap_values = explainer.shap_values(X_test_transformed)

    # ------------------------
    # 1️⃣ SHAP Global
    # ------------------------
    plt.figure()
    shap.summary_plot(
        shap_values[1],
        X_test_transformed,
        feature_names=feature_names,
        show=False
    )
    plt.tight_layout()
    plt.savefig(OUTPUT_PATH / "shap_global.png")
    plt.close()

    # ------------------------
    # 2️⃣ SHAP Local (1 cliente)
    # ------------------------
    index = 0  # primeiro cliente do teste

    plt.figure()
    shap.waterfall_plot(
        shap.Explanation(
            values=shap_values[1][index],
            base_values=explainer.expected_value[1],
            data=X_test_transformed[index],
            feature_names=feature_names
        ),
        show=False
    )
    plt.tight_layout()
    plt.savefig(OUTPUT_PATH / "shap_local.png")
    plt.close()
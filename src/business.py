import pandas as pd
import numpy as np

def simulate_retention(df, probabilities, threshold):
    df_sim = df.copy()
    df_sim["churn_probability"] = probabilities

    df_sim["predicted_churn"] = (
        df_sim["churn_probability"] >= threshold
    ).astype(int)

    high_risk = df_sim[df_sim["predicted_churn"] == 1]

    customers_at_risk = len(high_risk)

    annual_revenue_at_risk = (
        high_risk["MonthlyCharges"].sum() * 12
    )

    campaign_cost_per_customer = 20
    total_campaign_cost = customers_at_risk * campaign_cost_per_customer

    return {
        "customers_at_risk": customers_at_risk,
        "annual_revenue_at_risk": annual_revenue_at_risk,
        "campaign_cost": total_campaign_cost,
    }
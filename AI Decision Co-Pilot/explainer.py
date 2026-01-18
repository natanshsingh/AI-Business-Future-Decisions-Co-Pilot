import pandas as pd
import shap

def explain_decision(model, decision):
    explainer = shap.TreeExplainer(model)

    X = pd.DataFrame([decision])[[
        "price",
        "discount",
        "traffic",
        "cost",
        "conversion_rate",
        "refund_rate"
    ]]

    shap_values = explainer.shap_values(X)[0]

    impacts = {
        "price": shap_values[0],
        "discount": shap_values[1],
        "traffic": shap_values[2],
        "cost": shap_values[3],
        "conversion_rate": shap_values[4],
        "refund_rate": shap_values[5],
    }

    explanation_df = pd.DataFrame({
        "feature": impacts.keys(),
        "impact": impacts.values()
    }).sort_values(by="impact", ascending=False)

    return explanation_df, impacts

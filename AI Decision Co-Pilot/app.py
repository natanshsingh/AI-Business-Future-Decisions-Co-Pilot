import joblib
from decision_engine import (
    simulate_scenarios,
    select_best_decision,
    compute_confidence,
    compute_risk
)
from explainer import explain_decision

print("\n AI BUSINESS DECISION CO-PILOT\n")

price = float(input("Current price: "))
discount = float(input("Current discount (%): "))
traffic = float(input("Monthly traffic: "))
cost = float(input("Cost per unit: "))
conversion_rate = float(input("Conversion rate (0-1): "))
refund_rate = float(input("Refund rate (0-1): "))

model = joblib.load("model/revenue_model.pkl")

input_data = {
    "price": price,
    "discount": discount,
    "traffic": traffic,
    "cost": cost,
    "conversion_rate": conversion_rate,
    "refund_rate": refund_rate
}

scenarios = simulate_scenarios(input_data, model)
best_decision = select_best_decision(scenarios)

explanation_df, shap_impacts = explain_decision(model, best_decision)

all_revenues = [s["predicted_revenue"] for s in scenarios]
confidence = compute_confidence(best_decision["predicted_revenue"], all_revenues)
risk = compute_risk(best_decision, shap_impacts)



print("\n🚀 BEST NEXT DECISION")
print(f"Price              : ₹{best_decision['price']}")
print(f"Discount           : {best_decision['discount']}%")
print(f"Traffic            : {int(best_decision['traffic'])}")
print(f"Cost               : ₹{best_decision['cost']}")
print(f"Conversion Rate    : {best_decision['conversion_rate']}")
print(f"Refund Rate        : {best_decision['refund_rate']}")
print(f"Predicted Revenue  : ₹{best_decision['predicted_revenue']}")

print("\n📊 DECISION RELIABILITY")
print(f"Confidence Score   : {confidence}%")
print(f"Risk Level         : {risk}")

# =============== PRINT-READY WHY THIS WORKS =================

print("\n🔍 WHY THIS WORKS (Feature Contribution to Revenue)")
print(f"{'Feature':<15} {'Input Value':<12} {'Impact (₹)':>12}")
print("-" * 42)

for feature in ["conversion_rate", "traffic", "price", "discount", "cost", "refund_rate"]:
    input_val = best_decision[feature]
    impact_val = round(shap_impacts.get(feature, 0), 2)
    print(f"{feature:<15} {input_val:<12} {impact_val:>12}")


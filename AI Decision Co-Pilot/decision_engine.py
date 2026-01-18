import numpy as np

def simulate_scenarios(input_data, model):
    scenarios = []

    price = input_data["price"]
    discount = input_data["discount"]
    traffic = input_data["traffic"]
    cost = input_data["cost"]
    conversion_rate = input_data["conversion_rate"]
    refund_rate = input_data["refund_rate"]

    price_changes = [0.95, 1.0, 1.05]
    discount_changes = [0, discount]
    traffic_changes = [1.0]

    for p in price_changes:
        for d in discount_changes:
            for t in traffic_changes:
                scenario = {
                    "price": round(price * p, 2),
                    "discount": d,
                    "traffic": round(traffic * t, 0),
                    "cost": cost,
                    "conversion_rate": conversion_rate,
                    "refund_rate": refund_rate
                }

                X = [[
                    scenario["price"],
                    scenario["discount"],
                    scenario["traffic"],
                    scenario["cost"],
                    scenario["conversion_rate"],
                    scenario["refund_rate"]
                ]]

                revenue = model.predict(X)[0]
                scenario["predicted_revenue"] = round(revenue, 2)

                scenarios.append(scenario)

    return scenarios


def select_best_decision(scenarios):
    return max(scenarios, key=lambda x: x["predicted_revenue"])


def compute_confidence(best_revenue, all_revenues):
    wins = sum(best_revenue >= r for r in all_revenues)
    return round((wins / len(all_revenues)) * 100, 2)


def compute_risk(best_decision, shap_impacts):
    risk_score = 0

    if abs(shap_impacts.get("refund_rate", 0)) > 500:
        risk_score += 2

    if best_decision["price"] - best_decision["cost"] < 20:
        risk_score += 2

    if abs(shap_impacts.get("conversion_rate", 0)) > 10000:
        risk_score += 1

    if risk_score <= 1:
        return "Low"
    elif risk_score == 2:
        return "Medium"
    else:
        return "High"

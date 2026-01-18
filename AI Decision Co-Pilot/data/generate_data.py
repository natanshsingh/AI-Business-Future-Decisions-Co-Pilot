import numpy as np
import pandas as pd

np.random.seed(42)
rows = 1000

price = np.random.uniform(50, 150, rows)
discount = np.random.uniform(0, 30, rows)
traffic = np.random.randint(500, 10000, rows)
conversion = np.random.uniform(0.01, 0.1, rows)
refund = np.random.uniform(0.01, 0.05, rows)
cost = np.random.uniform(20, 80, rows)

revenue = price * traffic * conversion * (1 - discount/100) * (1 - refund)

df = pd.DataFrame({
    "price": price,
    "discount": discount,
    "traffic": traffic,
    "cost": cost,
    "conversion_rate": conversion,
    "refund_rate": refund,
    "revenue": revenue
})

df.to_csv("data/business_data.csv", index=False)
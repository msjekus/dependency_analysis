# Генерація синтетичних даних (.tsv)
import pandas as pd
import numpy as np
from pandas import DataFrame
np.random.seed(42)
# Клієнти за витратами
n_vip = 30 # VIP
n_med = 100 # Середні
n_low = 60 # Низькі
vip = DataFrame({
# Vip клієнти
"status": np.full(n_vip, "vip"),
# Витрати з нормальним розподілом
"total_spent": np.abs(np.random.normal(loc=2000, scale=300, size=n_vip)).astype(int),
# Кількість замовлень
"orders_count": np.random.poisson(lam=40, size=n_vip),
# Активність: час на сайті (хв)
"time_on_site": np.abs(np.random.normal(loc=80, scale=10, size=n_vip)).astype(int),
})
med = DataFrame({
# Medium клієнти
"status": np.full(n_med, "med"),
"total_spent": np.abs(np.random.normal(loc=500, scale=100, size=n_med)).astype(int),
"orders_count": np.random.poisson(lam=10, size=n_med),
"time_on_site": np.abs(np.random.normal(loc=60, scale=8, size=n_med)).astype(int),
})
low = DataFrame({
# Low клієнти
"status": np.full(n_low, "low"),
"total_spent": np.abs(np.random.normal(loc=70, scale=40, size=n_low)).astype(int),
"orders_count": np.random.poisson(lam=5, size=n_low),
"time_on_site": np.abs(np.random.normal(loc=60, scale=8, size=n_low)).astype(int),
})
# Всі клієнти
df = pd.concat([vip, med, low], ignore_index=True)
df = df.sample(frac=1, random_state=42).reset_index(drop=True)
# Генерація id від 1 до кількості клієнтів
df["customer_id"] = np.arange(1, n_vip + n_med + n_low + 1)
# Збереження
df.to_csv("customers.tsv", sep='\t', index=False)
print(df.head(10))



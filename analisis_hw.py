import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split

import torch
import torch.nn as nn
import torch.optim as optim

df = pd.read_csv("customers.tsv", sep="\t")

print(df.head())

X = df[["time_on_site"]].values.astype("float32")
y = df[["total_spent"]].values.astype("float32")

scaler_x = StandardScaler()
scaler_y = StandardScaler()

X_scaled = scaler_x.fit_transform(X)
y_scaled = scaler_y.fit_transform(y)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y_scaled, test_size=0.2, random_state=42
)

X_train_t = torch.tensor(X_train)
y_train_t = torch.tensor(y_train)
X_test_t = torch.tensor(X_test)
y_test_t = torch.tensor(y_test)

class RegressionModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, 16),
            nn.ReLU(),
            nn.Linear(16, 8),
            nn.ReLU(),
            nn.Linear(8, 1)
        )

    def forward(self, x):
        return self.net(x)

model = RegressionModel()
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)

#Навчання моделі
for epoch in range(1000):
    model.train()
    optimizer.zero_grad()
    outputs = model(X_train_t)
    loss = criterion(outputs, y_train_t)
    loss.backward()
    optimizer.step()
    if (epoch + 1) % 10 == 0:
        print(f"Epoch {epoch + 1}, loss: {loss.item():.4f}")

# Оцінка моделі
model.eval()
y_pred = model(X_test_t).detach().numpy()
test_loss = np.mean((y_pred - y_test) ** 2)

cluster_data = df[["time_on_site", "total_spent"]]

scaler = StandardScaler()
cluster_scaled = scaler.fit_transform(cluster_data)

kmeans = KMeans(n_clusters=3, random_state=42)
kmeans.fit(cluster_scaled)
df["cluster"] = kmeans.labels_

cluster_summary = df.groupby("cluster")[["time_on_site", "total_spent"]].mean()
print(cluster_summary)


# Побудова графіків
plt.figure(figsize=(7, 5))
plt.scatter(df["time_on_site"], df["total_spent"])
plt.xlabel("time_on_site")
plt.ylabel("total_spent")
plt.title("Scatter: time_on_site vs total_spent")
plt.savefig("scatter_time_vs_spent.png", dpi=200)

plt.figure(figsize=(7, 5))
plt.scatter(
    df["time_on_site"],
    df["total_spent"],
    c=df["cluster"],
    cmap="viridis"
)
plt.xlabel("time_on_site")
plt.ylabel("total_spent")
plt.title("Clusters")
plt.savefig("clusters.png", dpi=200)

print("Графіки збережено:")
print("scatter_time_vs_spent.png")
print("clusters.png")

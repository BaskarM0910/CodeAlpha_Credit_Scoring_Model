import pandas as pd
import numpy as np
import os
import joblib
import matplotlib.pyplot as plt

from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

print("="*60)
print("      CREDIT SCORING MODEL")
print("="*60)

# Create Dataset
X, y = make_classification(
    n_samples=1000,
    n_features=20,
    n_informative=15,
    n_redundant=5,
    random_state=42
)

columns = [f"Feature_{i}" for i in range(1, 21)]

df = pd.DataFrame(X, columns=columns)
df["Credit_Status"] = y

# Create data folder
os.makedirs("data", exist_ok=True)

# Save dataset
df.to_csv("data/credit_data.csv", index=False)

print("\nDataset Created Successfully!")
print(df.head())

# Features and Target
X = df.drop("Credit_Status", axis=1)
y = df["Credit_Status"]

# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining Data Shape:", X_train.shape)
print("Testing Data Shape:", X_test.shape)

# Models
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(random_state=42)
}

accuracy_list = []

best_model = None
best_accuracy = 0
best_model_name = ""

for name, model in models.items():

    model.fit(X_train, y_train)

    prediction = model.predict(X_test)

    accuracy = accuracy_score(y_test, prediction)

    print(f"{name} Accuracy : {accuracy*100:.2f}%")

    accuracy_list.append(accuracy*100)

    if accuracy > best_accuracy:
        best_accuracy = accuracy
        best_model = model
        best_model_name = name

# Create folders
os.makedirs("models", exist_ok=True)
os.makedirs("reports", exist_ok=True)

# Save Model
joblib.dump(best_model, "models/credit_scoring_model.pkl")

# Accuracy Graph
plt.figure(figsize=(8,5))
plt.bar(models.keys(), accuracy_list)
plt.title("Credit Scoring Model Accuracy Comparison")
plt.xlabel("Models")
plt.ylabel("Accuracy (%)")
plt.savefig("reports/model_accuracy.png")
plt.show()

print("\n====================================")
print("Best Model :", best_model_name)
print(f"Accuracy   : {best_accuracy*100:.2f}%")
print("Model Saved Successfully!")
print("====================================")
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
from sklearn.metrics import confusion_matrix
import shap
import warnings
warnings.filterwarnings("ignore")

# Load dataset
data = pd.read_csv("/Users/utkarshrv/Documents/BSBI Assignments/AI Assigment/project/lung_disease_v1.csv")

print("Shape:", data.shape)
print("\nHead:")
print(data.head())

print("\nInfo:")
print(data.info())

print("\nDescribe (numeric):")
print(data.describe())

print("\nMissing values per column:")
print(data.isnull().sum())

# Target distributions
print("\nDisease type distribution:")
print(data["disease_type"].value_counts())

print("\nSeverity distribution:")
print(data["severity"].value_counts())

# Visualizations

# Disease type barplot
plt.figure(figsize=(8, 4))
data["disease_type"].value_counts().plot(kind="bar")
plt.title("Disease Type Distribution")
plt.xlabel("Disease type")
plt.ylabel("Count")
plt.tight_layout()
plt.show()

# Severity barplot
plt.figure(figsize=(6, 4))
data["severity"].value_counts().plot(kind="bar", color="orange")
plt.title("Severity Distribution")
plt.xlabel("Severity")
plt.ylabel("Count")
plt.tight_layout()
plt.show()

# Age histogram
plt.figure(figsize=(8, 4))
data["age"].hist(bins=30)
plt.title("Age Distribution")
plt.xlabel("Age")
plt.ylabel("Frequency")
plt.tight_layout()
plt.show()

# Correlation heatmap for numeric features
numeric_cols = data.select_dtypes(include="number").columns
plt.figure(figsize=(10, 8))
corr = data[numeric_cols].corr()
sns.heatmap(corr, cmap="coolwarm", center=0)
plt.title("Correlation Heatmap (Numeric Features)")
plt.tight_layout()
plt.show()

# Features (X) and target (y)
y = data["disease_type"]
X = data.drop(columns=["patient_id", "disease_type", "severity"])

# Train–test split (stratified)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print("\nTrain shape:", X_train.shape, " Test shape:", X_test.shape)

# Code categorical columns
categorical_cols = X_train.select_dtypes(include=['object']).columns

label_encoders = {}
for col in categorical_cols:
    le = LabelEncoder()
    X_train[col] = le.fit_transform(X_train[col])
    X_test[col] = le.transform(X_test[col])
    label_encoders[col] = le

# 6) Standardize numeric features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, multi_class="multinomial"),
    "SVM": SVC(kernel="rbf", probability=True),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
    "KNN": KNeighborsClassifier(n_neighbors=5),
    "Gradient Boosting": GradientBoostingClassifier(random_state=42),
}

results = {}

for name, model in models.items():
    print(f"\n=== {name} ===")
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
    rec = recall_score(y_test, y_pred, average="weighted", zero_division=0)
    f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)

    results[name] = [acc, prec, rec, f1]
    print(f"Accuracy : {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall   : {rec:.4f}")
    print(f"F1-score : {f1:.4f}")
    print("\nClassification report:")
    print(classification_report(y_test, y_pred))

# Summary of results
results_df = pd.DataFrame(results, index=["Accuracy", "Precision", "Recall", "F1-score"]).T
print("\n=== Summary of Results ===")
print(results_df)

from sklearn.model_selection import GridSearchCV

# Gradient Boosting tuning
print("\n=== Tuning Gradient Boosting ===")
gb_params = {
    "n_estimators": [100, 200],
    "learning_rate": [0.01, 0.1],
    "max_depth": [5, 7, 10]
}
gb_grid = GridSearchCV(GradientBoostingClassifier(random_state=42), gb_params, cv=5, scoring="f1_weighted", n_jobs=-1)
gb_grid.fit(X_train_scaled, y_train)
print(f"Best params: {gb_grid.best_params_}")
print(f"Best CV F1: {gb_grid.best_score_:.4f}")

gb_best = gb_grid.best_estimator_
y_pred_gb = gb_best.predict(X_test_scaled)
gb_f1_tuned = f1_score(y_test, y_pred_gb, average="weighted")
print(f"Test F1 after tuning: {gb_f1_tuned:.4f}")

# Random Forest tuning
print("\n=== Tuning Random Forest ===")
rf_params = {
    "n_estimators": [100, 200, 300],
    "max_depth": [15, 20, 25],
    "min_samples_split": [2, 5]
}
rf_grid = GridSearchCV(RandomForestClassifier(random_state=42), rf_params, cv=5, scoring="f1_weighted", n_jobs=-1)
rf_grid.fit(X_train_scaled, y_train)
print(f"Best params: {rf_grid.best_params_}")
print(f"Best CV F1: {rf_grid.best_score_:.4f}")

rf_best = rf_grid.best_estimator_
y_pred_rf = rf_best.predict(X_test_scaled)
rf_f1_tuned = f1_score(y_test, y_pred_rf, average="weighted")
print(f"Test F1 after tuning: {rf_f1_tuned:.4f}")

# Compare before/after
print("\n=== Tuning Summary ===")
print(f"Gradient Boosting: {0.929949:.4f} → {gb_f1_tuned:.4f}")
print(f"Random Forest: {0.928511:.4f} → {rf_f1_tuned:.4f}")

print("\n=== SHAP Feature Importance (Random Forest) ===")

explainer = shap.TreeExplainer(rf_best)

# Take a small subset of the scaled test data
X_shap_full = X_test_scaled[:30]   # 30 samples

# RF clearly uses 5 features most strongly, so limit to those for clarity
X_shap = X_shap_full[:, :5]        # (30, 5)

# Compute SHAP values on this subset
shap_values_list = explainer.shap_values(X_shap, check_additivity=False)
shap_values = shap_values_list[0]  # (30, 5)

print("shap_values shape:", shap_values.shape)
print("X_shap shape:", X_shap.shape)

# Generic feature names for the 5 features
n_features = X_shap.shape[1]
generic_names = [f"Feature {i}" for i in range(n_features)]

# Summary bar plot
shap.summary_plot(
    shap_values,
    X_shap,
    feature_names=generic_names,
    plot_type="bar"
)



import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline

from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

# 1. Load dataset
df = pd.read_csv("bank.csv", sep=";")

print("Dataset rows:", len(df))

# 2. Select input columns
numeric = ["age", "balance", "campaign", "previous"]

categorical = [
    "job", "education", "housing", "loan"
]

X = df[numeric + categorical]
y = df["y"].map({"no": 0, "yes": 1})

# 3. Split into 80% temporary and 20% test
X_temp, X_test, y_temp, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# 4. Divide temporary data into 60% train and 20% validation
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp,
    test_size=0.25,
    random_state=42,
    stratify=y_temp
)

print("Training rows:", len(X_train))
print("Validation rows:", len(X_val))
print("Testing rows:", len(X_test))


# 5. Preprocessing function
def create_preprocessing():

    return ColumnTransformer([
        ("numbers", StandardScaler(), numeric),

        ("categories", OneHotEncoder(
            handle_unknown="ignore"
        ), categorical)
    ])


# 6. Candidate models
candidates = []

# KNN models
for k in [3, 5, 9]:

    model = Pipeline([
        ("prepare", create_preprocessing()),
        ("model", KNeighborsClassifier(n_neighbors=k))
    ])

    candidates.append((f"KNN (k={k})", model))


# Decision Tree models
for depth in [3, 5, 8]:

    model = Pipeline([
        ("prepare", create_preprocessing()),
        ("model", DecisionTreeClassifier(
            max_depth=depth,
            random_state=42
        ))
    ])

    candidates.append((f"Decision Tree (depth={depth})", model))


# 7. Train and evaluate all six candidates
results = []

print("\nVALIDATION RESULTS")
print("-----------------------------------")

for name, model in candidates:

    model.fit(X_train, y_train)

    val_predicted = model.predict(X_val)

    score = f1_score(
        y_val,
        val_predicted,
        zero_division=0
    )

    print(f"{name}: F1-score = {score:.3f}")

    results.append((name, model, score))


# 8. Select model with highest validation F1
best_name, best_model, best_score = max(
    results,
    key=lambda item: item[2]
)

print("\nBEST MODEL SELECTION")
print("-----------------------------------")

print("Chosen classifier:", best_name)
print("Best validation F1-score:", round(best_score, 3))


# 9. Final evaluation on untouched test data
test_predicted = best_model.predict(X_test)

test_probability = best_model.predict_proba(X_test)[:, 1]

precision = precision_score(
    y_test, test_predicted, zero_division=0
)

recall = recall_score(
    y_test, test_predicted, zero_division=0
)

f1 = f1_score(
    y_test, test_predicted, zero_division=0
)

auc = roc_auc_score(
    y_test, test_probability
)

print("\nFINAL TEST RESULTS")
print("-----------------------------------")

print("Confusion matrix:")
print(confusion_matrix(
    y_test,
    test_predicted,
    labels=[0, 1]
))

print("Precision:", round(precision, 3))
print("Recall:", round(recall, 3))
print("F1-score:", round(f1, 3))
print("ROC-AUC:", round(auc, 3))


# 10. Conclusion
print("\nCONCLUSION")

print(
    "False negatives are clients who actually subscribe "
    "but the model predicts that they will not subscribe."
)

print(
    "Recall measures how many actual subscribers are correctly "
    "identified. Higher recall means fewer missed subscribers."
)

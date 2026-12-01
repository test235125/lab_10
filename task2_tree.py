
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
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

# 2. Select columns
numeric = ["balance", "campaign"]
categorical = ["education", "marital"]

X = df[numeric + categorical]
y = df["y"].map({"no": 0, "yes": 1})

# 3. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Dataset rows:", len(df))
print("Train/test rows:", len(X_train), "/", len(X_test))


# Function to create preprocessing
def create_preprocessing():
    return ColumnTransformer([
        ("numbers", StandardScaler(), numeric),
        ("categories", OneHotEncoder(handle_unknown="ignore"),
         categorical)
    ])


# Function to train and evaluate Decision Tree
def evaluate_tree(depth):

    model = Pipeline([
        ("prepare", create_preprocessing()),
        ("model", DecisionTreeClassifier(
            max_depth=depth,
            random_state=42
        ))
    ])

    model.fit(X_train, y_train)

    predicted = model.predict(X_test)
    probability = model.predict_proba(X_test)[:, 1]

    precision = precision_score(
        y_test, predicted, zero_division=0
    )

    recall = recall_score(
        y_test, predicted, zero_division=0
    )

    f1 = f1_score(
        y_test, predicted, zero_division=0
    )

    auc = roc_auc_score(y_test, probability)

    print(f"\nDECISION TREE - DEPTH {depth}")

    print("Confusion matrix:")
    print(confusion_matrix(y_test, predicted, labels=[0, 1]))

    print("Precision:", round(precision, 3))
    print("Recall:", round(recall, 3))
    print("F1-score:", round(f1, 3))
    print("ROC-AUC:", round(auc, 3))

    return f1, auc


# 4. Evaluate depth 4
f1_4, auc_4 = evaluate_tree(4)

# 5. Evaluate depth 8
f1_8, auc_8 = evaluate_tree(8)

# 6. Comparison table
print("\nCOMPARISON TABLE")
print("-------------------------------")
print("Depth | F1-score | ROC-AUC")
print("-------------------------------")
print(f"4     | {f1_4:.3f}    | {auc_4:.3f}")
print(f"8     | {f1_8:.3f}    | {auc_8:.3f}")

# 7. Better depth
if f1_4 > f1_8:
    print("\nDepth 4 has the better test F1-score.")
elif f1_8 > f1_4:
    print("\nDepth 8 has the better test F1-score.")
else:
    print("\nBoth depths have equal test F1-scores.")

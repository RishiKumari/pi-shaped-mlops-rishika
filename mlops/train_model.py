
import joblib
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
import os

OUTPUT_DIR = "artifacts"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 1. Load dataset
iris = load_iris()
X = pd.DataFrame(iris.data, columns=iris.feature_names)
y = pd.Series(iris.target, name="species")

# 1.a Quick EDA (prints)
print("Shape:", X.shape)
print("Columns:", X.columns.tolist())
print(X.describe().T)
print("Class distribution:\n", y.value_counts())

# 1.b Missing values
print("Missing values per column:\n", X.isnull().sum())

# 1.c Train-test split
X_train, X_test, y_train, y_test = train_test_split(
X, y, test_size=0.2, random_state=42, stratify=y
)

# 2. Build pipeline (preprocessor + model)
preprocessor = ColumnTransformer([
("num", StandardScaler(), X.columns.tolist())
])

clf = Pipeline([
("pre", preprocessor),
("rf", RandomForestClassifier(n_estimators=100, random_state=42))
])

# Train
clf.fit(X_train, y_train)

# Evaluate
y_pred = clf.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Classification report:\n", classification_report(y_test, y_pred, target_names=iris.target_names))

# Save artifacts
model_path = os.path.join(OUTPUT_DIR, "model.pkl")
joblib.dump(clf, model_path)
print(f"Saved trained pipeline to {model_path}")

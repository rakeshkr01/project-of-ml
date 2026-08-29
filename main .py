import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# 1. Load Dataset
df = pd.read_csv("your_dataset.csv")

print("Dataset Loaded")
print(df.head())
print("Shape:", df.shape)

# 2. Target Column
TARGET = "target"

# 3. Separate X and y
X = df.drop(columns=[TARGET])
y = df[TARGET]

# 4. Convert categorical columns into numbers
for column in X.select_dtypes(include=["object"]).columns:
    encoder = LabelEncoder()
    X[column] = encoder.fit_transform(X[column].astype(str))

# Convert target into numbers if categorical
if y.dtype == "object":
    encoder = LabelEncoder()
    y = encoder.fit_transform(y.astype(str))

# 5. Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)

# 6. Logistic Regression Model
model = LogisticRegression(max_iter=1000)

model.fit(X_train, y_train)

# 7. Prediction
y_pred = model.predict(X_test)

# 8. Evaluation
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average="weighted")
recall = recall_score(y_test, y_pred, average="weighted")
f1 = f1_score(y_test, y_pred, average="weighted")

print("\nLogistic Regression Results")
print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("F1 Score:", f1)

# 9. Confusion Matrix
print("\nConfusion Matrix:")
cm = confusion_matrix(y_test, y_pred)
print(cm)

# 10. Classification Report
print("\nClassification Report:")
print(classification_report(y_test, y_pred))
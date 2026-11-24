
from pathlib import Path

import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import joblib

# 1. Define project paths
MODEL_DIR = Path(__file__).resolve().parent
DATA_PATH = MODEL_DIR / "16P.csv"

# 2. Load dataset
df = pd.read_csv(DATA_PATH, encoding="latin1")

print("Original dataset shape:", df.shape)

# 3. Remove unnecessary column and duplicates
df = df.drop("Response Id", axis=1)
df = df.drop_duplicates().reset_index(drop=True)

print("Dataset after cleaning:", df.shape)

# 4. Separate features and target
y = df.pop("Personality")
questions = list(df.columns)

print("Number of questions:", len(questions))

# 5. Encode personality labels
le = LabelEncoder()
y = le.fit_transform(y)

print("Personality classes:", list(le.classes_))

# 6. Split dataset
x_train, x_test, y_train, y_test = train_test_split(
    df,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training samples:", len(x_train))
print("Testing samples:", len(x_test))

# 7. Create and train SVM model
sv = SVC(
    C=1,
    gamma=0.01,
    kernel="rbf"
)

print("\nTraining SVM model...")

sv.fit(x_train, y_train)

print("Training completed!")

# 8. Evaluate model
train_accuracy = accuracy_score(
    y_train,
    sv.predict(x_train)
)

test_predictions = sv.predict(x_test)

test_accuracy = accuracy_score(
    y_test,
    test_predictions
)

print("\n========== MODEL PERFORMANCE ==========")
print("Training Accuracy:", train_accuracy)
print("Testing Accuracy:", test_accuracy)

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        test_predictions,
        target_names=le.classes_
    )
)

# 9. Save trained artifacts
joblib.dump(sv, MODEL_DIR / "svc_model.pkl")
joblib.dump(le, MODEL_DIR / "label_encoder.pkl")
joblib.dump(questions, MODEL_DIR / "questions.pkl")

print("\n========== SAVING COMPLETED ==========")
print("SVM model saved successfully!")
print("Label encoder saved successfully!")
print("Questions saved successfully!")
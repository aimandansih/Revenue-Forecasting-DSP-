
import pandas as pd
import time
import matplotlib.pyplot as plt
import joblib

from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

# 1. Load VADER labelled dataset
path = "D:/AIMAN/DSP/Dataset/RealData/eda_results/master_dataset_vader_english.csv"

df = pd.read_csv(path, low_memory=False)

df = df.dropna(subset=["text", "predicted_sentiment"])
df = df[df["text"].str.strip() != ""]

# 2. Stratified sample for initial model comparison
df = df.groupby("predicted_sentiment", group_keys=False).sample(
    n=50000,
    random_state=42
)

X = df["text"]
y = df["predicted_sentiment"]

# 3. Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 4. Define supervised learning models
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Naive Bayes": MultinomialNB(),
    "Linear SVM": LinearSVC(),
    "Decision Tree": DecisionTreeClassifier(
        max_depth=100,
        random_state=42
    )
}

results = []

# 5. Model training and evaluation
for name, classifier in models.items():

    print("\nTraining:", name)
    start = time.time()

    model = Pipeline([
        ("tfidf", TfidfVectorizer(
            max_features=20000,
            ngram_range=(1, 2),
            stop_words="english"
        )),
        ("classifier", classifier)
    ])

    model.fit(X_train, y_train)

    # Save trained Linear SVM pipeline
    if name == "Linear SVM":
        model_path = "D:/AIMAN/DSP/Dataset/RealData/eda_results/linear_svm_pipeline.pkl"
        joblib.dump(model, model_path)
        print(f"Linear SVM pipeline saved: {model_path}")

    predictions = model.predict(X_test)

    # Confusion Matrix for Linear SVM
    if name == "Linear SVM":

        cm = confusion_matrix(
            y_test,
            predictions,
            labels=["Negative", "Neutral", "Positive"]
        )

        disp = ConfusionMatrixDisplay(
            confusion_matrix=cm,
            display_labels=["Negative", "Neutral", "Positive"]
        )

        disp.plot(cmap="Blues", values_format="d")

        plt.title("Confusion Matrix - Linear SVM")
        plt.tight_layout()

        plt.savefig(
            "D:/AIMAN/DSP/Dataset/RealData/eda_results/confusion_matrix_svm.png",
            dpi=300
        )

        plt.show()
        plt.close()

    results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(
            y_test, predictions, average="weighted"
        ),
        "Recall": recall_score(
            y_test, predictions, average="weighted"
        ),
        "F1-Score": f1_score(
            y_test, predictions, average="weighted"
        ),
        "Training Time (seconds)": round(time.time() - start, 2)
    })

    print(classification_report(y_test, predictions))

# 6. Compare models
comparison = pd.DataFrame(results).sort_values(
    by="F1-Score",
    ascending=False
)

print("\nMODEL COMPARISON")
print("=" * 80)
print(comparison.to_string(index=False))

comparison.to_csv(
    "D:/AIMAN/DSP/Dataset/RealData/eda_results/model_comparison.csv",
    index=False
)

print("\nResults saved successfully.")

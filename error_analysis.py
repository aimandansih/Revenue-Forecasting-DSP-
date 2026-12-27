
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix

# 1. Load dataset
data_path = "D:/AIMAN/DSP/Dataset/RealData/eda_results/master_dataset_vader_english.csv"

df = pd.read_csv(data_path, low_memory=False)

df = df.dropna(subset=["text", "predicted_sentiment"])
df = df[df["text"].str.strip() != ""]

# 2. Reproduce the same sample used during model training
df = df.groupby("predicted_sentiment", group_keys=False).sample(
    n=50000,
    random_state=42
)

X = df["text"]
y = df["predicted_sentiment"]

# 3. Reproduce the same train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 4. Load trained Linear SVM pipeline
model_path = "D:/AIMAN/DSP/Dataset/RealData/eda_results/linear_svm_pipeline.pkl"

model = joblib.load(model_path)

# 5. Predict test data
predictions = model.predict(X_test)

# 6. Identify misclassified records
error_df = pd.DataFrame({
    "Text": X_test.values,
    "Actual Sentiment": y_test.values,
    "Predicted Sentiment": predictions
})

error_df = error_df[
    error_df["Actual Sentiment"] != error_df["Predicted Sentiment"]
]

# 7. Display error summary
print("\nERROR ANALYSIS SUMMARY")
print("=" * 60)

print("Total test records:", len(X_test))
print("Correct predictions:", len(X_test) - len(error_df))
print("Misclassified records:", len(error_df))
print("Error rate:", round(len(error_df) / len(X_test) * 100, 2), "%")

print("\nMisclassification by actual and predicted sentiment:")
print(pd.crosstab(
    error_df["Actual Sentiment"],
    error_df["Predicted Sentiment"]
))

# 8. Display sample misclassified records
print("\nSAMPLE MISCLASSIFIED TEXTS")
print("=" * 60)

for index, row in error_df.head(10).iterrows():
    print(f"\nText: {row['Text']}")
    print(f"Actual: {row['Actual Sentiment']}")
    print(f"Predicted: {row['Predicted Sentiment']}")

# 9. Save misclassified records
output_path = "D:/AIMAN/DSP/Dataset/RealData/eda_results/linear_svm_errors.csv"

error_df.to_csv(output_path, index=False)

print("\nError analysis completed.")
print("Results saved to:", output_path)

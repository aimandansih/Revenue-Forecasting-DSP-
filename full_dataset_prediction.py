
import pandas as pd
import joblib

# 1. Load complete VADER English dataset
input_path = "D:/AIMAN/DSP/Dataset/RealData/eda_results/master_dataset_vader_english.csv"

df = pd.read_csv(input_path, low_memory=False)

df = df.dropna(subset=["text"])
df = df[df["text"].str.strip() != ""]

# 2. Load trained Linear SVM pipeline
model_path = "D:/AIMAN/DSP/Dataset/RealData/eda_results/linear_svm_pipeline.pkl"

model = joblib.load(model_path)

# 3. Predict sentiment for the full English dataset
print("Predicting sentiment for the full English dataset...")

df["svm_predicted_sentiment"] = model.predict(df["text"])

# 4. Display sentiment distribution
print("\nLINEAR SVM SENTIMENT DISTRIBUTION")
print("=" * 50)

print(df["svm_predicted_sentiment"].value_counts())

print("\nPercentage distribution:")
print(
    df["svm_predicted_sentiment"]
    .value_counts(normalize=True)
    .mul(100)
    .round(2)
)

# 5. Save prediction results
output_path = "D:/AIMAN/DSP/Dataset/RealData/eda_results/master_dataset_svm_english.csv"

df.to_csv(output_path, index=False)

print("\nFull dataset prediction completed.")
print("Total records:", len(df))
print("Saved to:", output_path)

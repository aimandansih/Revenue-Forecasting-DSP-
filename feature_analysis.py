
import joblib
import pandas as pd

# 1. Load trained Linear SVM pipeline
model_path = "D:/AIMAN/DSP/Dataset/RealData/eda_results/linear_svm_pipeline.pkl"

model = joblib.load(model_path)

# 2. Extract TF-IDF features and SVM coefficients
tfidf = model.named_steps["tfidf"]
svm = model.named_steps["classifier"]

feature_names = tfidf.get_feature_names_out()
classes = svm.classes_

# 3. Identify top 20 features for each sentiment class
results = []

for index, sentiment in enumerate(classes):

    coefficients = svm.coef_[index]

    top_indices = coefficients.argsort()[-20:][::-1]

    print(f"\nTop 20 Features - {sentiment}")
    print("-" * 50)

    for rank, feature_index in enumerate(top_indices, start=1):

        word = feature_names[feature_index]
        weight = coefficients[feature_index]

        results.append({
            "Sentiment": sentiment,
            "Rank": rank,
            "Feature": word,
            "Coefficient": weight
        })

        print(f"{rank:2}. {word:<25} {weight:.4f}")

# 4. Save feature analysis results
results_df = pd.DataFrame(results)

output_path = "D:/AIMAN/DSP/Dataset/RealData/eda_results/linear_svm_feature_analysis.csv"

results_df.to_csv(output_path, index=False)

print("\nFeature analysis completed.")
print(f"Results saved to: {output_path}")

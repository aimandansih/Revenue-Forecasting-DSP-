
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# ============================================================
# 1. DEFINE FILE PATHS
# ============================================================

data_folder = Path("D:/AIMAN/DSP/Dataset/RealData/eda_results")

vader_path = data_folder / "master_dataset_vader_english.csv"
svm_path = data_folder / "master_dataset_svm_english.csv"

# ============================================================
# 2. LOAD DATASETS
# ============================================================

vader_df = pd.read_csv(vader_path, low_memory=False)
svm_df = pd.read_csv(svm_path, low_memory=False)

# ============================================================
# 3. VADER SENTIMENT DISTRIBUTION
# ============================================================

sentiment_order = ["Positive", "Neutral", "Negative"]

vader_counts = (
    vader_df["predicted_sentiment"]
    .value_counts()
    .reindex(sentiment_order, fill_value=0)
)

vader_percentages = (
    vader_df["predicted_sentiment"]
    .value_counts(normalize=True)
    .reindex(sentiment_order, fill_value=0) * 100
)

print("\nVADER SENTIMENT DISTRIBUTION")
print("=" * 60)
print("Total VADER Records:", len(vader_df))
print("\nSentiment Counts:")
print(vader_counts)
print("\nPercentage Distribution:")
print(vader_percentages.round(2))

# ============================================================
# 4. LINEAR SVM SENTIMENT DISTRIBUTION
# ============================================================

svm_counts = (
    svm_df["svm_predicted_sentiment"]
    .value_counts()
    .reindex(sentiment_order, fill_value=0)
)

svm_percentages = (
    svm_df["svm_predicted_sentiment"]
    .value_counts(normalize=True)
    .reindex(sentiment_order, fill_value=0) * 100
)

print("\nLINEAR SVM SENTIMENT DISTRIBUTION")
print("=" * 60)
print("Total SVM Records:", len(svm_df))
print("\nSentiment Counts:")
print(svm_counts)
print("\nPercentage Distribution:")
print(svm_percentages.round(2))

# ============================================================
# 5. COMPARE SENTIMENT DISTRIBUTIONS
# ============================================================

comparison = pd.DataFrame({
    "VADER Count": vader_counts,
    "Linear SVM Count": svm_counts,
    "VADER (%)": vader_percentages,
    "Linear SVM (%)": svm_percentages
})

comparison["Percentage Difference"] = (
    comparison["Linear SVM (%)"] - comparison["VADER (%)"]
)

print("\nVADER VS LINEAR SVM COMPARISON")
print("=" * 80)
print(comparison.round(2))

# Save comparison table
comparison_path = data_folder / "vader_svm_comparison.csv"
comparison.to_csv(comparison_path)

print("\nComparison saved to:", comparison_path)

# ============================================================
# 6. CALCULATE OVERALL AGREEMENT
# ============================================================

print("\nOVERALL AGREEMENT")
print("=" * 60)

if len(vader_df) == len(svm_df):

    # Check whether both datasets have the same text records
    same_text = vader_df["text"].reset_index(drop=True).equals(
        svm_df["text"].reset_index(drop=True)
    )

    if same_text:

        agreement = (
            vader_df["predicted_sentiment"].reset_index(drop=True)
            == svm_df["svm_predicted_sentiment"].reset_index(drop=True)
        ).mean() * 100

        print("Overall Agreement:", round(agreement, 2), "%")

    else:
        print("Agreement not calculated.")
        print("Reason: Text records or their order are different.")

else:
    print("Agreement not calculated.")
    print("Reason: Different number of records.")

# ============================================================
# 7. VADER SENTIMENT DISTRIBUTION BAR CHART
# ============================================================

plt.figure(figsize=(8, 5))

bars = plt.bar(
    vader_counts.index,
    vader_counts.values
)

plt.title("VADER Sentiment Distribution")
plt.xlabel("Sentiment Category")
plt.ylabel("Number of Records")

plt.ylim(0, max(vader_counts.values) * 1.15)

for bar, count, percentage in zip(
    bars, vader_counts.values, vader_percentages.values
):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height(),
        f"{count:,}\n({percentage:.2f}%)",
        ha="center",
        va="bottom"
    )

plt.tight_layout()

vader_chart_path = data_folder / "vader_sentiment_distribution.png"
plt.savefig(vader_chart_path, dpi=300, bbox_inches="tight")
plt.show()

print("\nVADER chart saved to:", vader_chart_path)

# ============================================================
# 8. LINEAR SVM SENTIMENT DISTRIBUTION BAR CHART
# ============================================================

plt.figure(figsize=(8, 5))

bars = plt.bar(
    svm_counts.index,
    svm_counts.values
)

plt.title("Linear SVM Sentiment Distribution")
plt.xlabel("Sentiment Category")
plt.ylabel("Number of Records")

plt.ylim(0, max(svm_counts.values) * 1.15)

for bar, count, percentage in zip(
    bars, svm_counts.values, svm_percentages.values
):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height(),
        f"{count:,}\n({percentage:.2f}%)",
        ha="center",
        va="bottom"
    )

plt.tight_layout()

svm_chart_path = data_folder / "svm_sentiment_distribution.png"
plt.savefig(svm_chart_path, dpi=300, bbox_inches="tight")
plt.show()

print("\nLinear SVM chart saved to:", svm_chart_path)

# ============================================================
# 9. COMPLETION
# ============================================================

print("\nALL SENTIMENT ANALYSIS AND VISUALIZATION COMPLETED.")
print("=" * 60)

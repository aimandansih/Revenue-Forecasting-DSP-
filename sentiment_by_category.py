
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# ============================================================
# 1. DEFINE FILE PATHS
# ============================================================

data_folder = Path("D:/AIMAN/DSP/Dataset/RealData/eda_results")

input_path = data_folder / "master_dataset_svm_english.csv"

output_folder = data_folder / "sentiment_by_category"
output_folder.mkdir(parents=True, exist_ok=True)

# ============================================================
# 2. LOAD DATASET
# ============================================================

df = pd.read_csv(input_path, low_memory=False)

print("=" * 70)
print("SENTIMENT ANALYSIS BY IT CATEGORY")
print("=" * 70)

print("\nOriginal Dataset Shape:", df.shape)

# Check required columns
required_columns = ["topic", "svm_predicted_sentiment"]

for col in required_columns:
    if col not in df.columns:
        raise ValueError(f"Required column not found: {col}")

# ============================================================
# 3. SELECT AND CLEAN REQUIRED DATA
# ============================================================

analysis_df = df[required_columns].copy()

analysis_df = analysis_df.dropna(
    subset=["topic", "svm_predicted_sentiment"]
)

analysis_df["topic"] = analysis_df["topic"].astype(str)
analysis_df["svm_predicted_sentiment"] = (
    analysis_df["svm_predicted_sentiment"].astype(str).str.strip()
)

analysis_df = analysis_df[
    (analysis_df["topic"].str.strip() != "") &
    (analysis_df["svm_predicted_sentiment"].str.strip() != "")
]

print("\nRecords Available for Analysis:", len(analysis_df))

# ============================================================
# 4. SPLIT MULTIPLE IT TOPICS
# ============================================================

# Each topic in a multi-topic record becomes a separate row.
analysis_df["topic"] = analysis_df["topic"].str.split(";")

analysis_df = analysis_df.explode("topic")

analysis_df["topic"] = analysis_df["topic"].str.strip()

analysis_df = analysis_df[
    analysis_df["topic"] != ""
]

print("Total Topic Assignments:", len(analysis_df))

# ============================================================
# 5. SENTIMENT DISTRIBUTION BY IT CATEGORY
# ============================================================

sentiment_order = ["Positive", "Neutral", "Negative"]

# Count sentiment records for each IT category
sentiment_counts = pd.crosstab(
    analysis_df["topic"],
    analysis_df["svm_predicted_sentiment"]
)

# Ensure consistent sentiment columns
sentiment_counts = sentiment_counts.reindex(
    columns=sentiment_order,
    fill_value=0
)

# Sort categories by total number of records
sentiment_counts["Total Records"] = sentiment_counts.sum(axis=1)

sentiment_counts = sentiment_counts.sort_values(
    by="Total Records",
    ascending=False
)

print("\nSENTIMENT COUNTS BY IT CATEGORY")
print("=" * 70)
print(sentiment_counts.to_string())

# ============================================================
# 6. CALCULATE SENTIMENT PERCENTAGES
# ============================================================

sentiment_percentages = (
    sentiment_counts[sentiment_order]
    .div(sentiment_counts["Total Records"], axis=0)
    * 100
)

sentiment_percentages = sentiment_percentages.round(2)

print("\nSENTIMENT PERCENTAGES BY IT CATEGORY")
print("=" * 70)
print(sentiment_percentages.to_string())

# ============================================================
# 7. COMBINE COUNTS AND PERCENTAGES
# ============================================================

results = sentiment_counts.copy()

for sentiment in sentiment_order:
    results[f"{sentiment} (%)"] = sentiment_percentages[sentiment]

print("\nFINAL SENTIMENT ANALYSIS SUMMARY")
print("=" * 70)
print(results.to_string())

# ============================================================
# 8. SAVE ANALYSIS RESULTS
# ============================================================

count_path = output_folder / "sentiment_category_counts.csv"

percentage_path = output_folder / "sentiment_category_percentages.csv"

summary_path = output_folder / "sentiment_category_summary.csv"

sentiment_counts.to_csv(count_path)

sentiment_percentages.to_csv(percentage_path)

results.to_csv(summary_path)

print("\nAnalysis results saved:")
print(count_path)
print(percentage_path)
print(summary_path)

# ============================================================
# 9. CREATE 100% STACKED BAR CHART
# ============================================================

ax = sentiment_percentages.plot(
    kind="bar",
    stacked=True,
    figsize=(13, 7)
)

ax.set_title("Sentiment Distribution by IT Category")
ax.set_xlabel("IT Category")
ax.set_ylabel("Percentage of Sentiment (%)")

ax.set_ylim(0, 100)

ax.legend(
    title="Sentiment",
    bbox_to_anchor=(1.02, 1),
    loc="upper left"
)

plt.xticks(rotation=45, ha="right")

plt.tight_layout()

percentage_chart_path = (
    output_folder / "sentiment_by_category_percentage.png"
)

plt.savefig(
    percentage_chart_path,
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\nPercentage chart saved:", percentage_chart_path)

# ============================================================
# 10. CREATE STACKED BAR CHART (RECORD COUNTS)
# ============================================================

ax = sentiment_counts[sentiment_order].plot(
    kind="bar",
    stacked=True,
    figsize=(13, 7)
)

ax.set_title("Sentiment Counts by IT Category")
ax.set_xlabel("IT Category")
ax.set_ylabel("Number of Records")

ax.legend(
    title="Sentiment",
    bbox_to_anchor=(1.02, 1),
    loc="upper left"
)

plt.xticks(rotation=45, ha="right")

plt.tight_layout()

count_chart_path = (
    output_folder / "sentiment_by_category_counts.png"
)

plt.savefig(
    count_chart_path,
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\nCount chart saved:", count_chart_path)

# ============================================================
# 11. COMPLETION SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("SENTIMENT ANALYSIS BY IT CATEGORY COMPLETED")
print("=" * 70)

print("Number of IT Categories:", len(sentiment_counts))
print("Total Topic Assignments:", len(analysis_df))
print("Results Folder:", output_folder)

print("\nALL ANALYSIS COMPLETED SUCCESSFULLY.")

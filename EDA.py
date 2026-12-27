
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import re

# ============================================================
# 1. LOAD MASTER DATASET
# ============================================================

df = pd.read_csv(
    "D:/AIMAN/DSP/Dataset/RealData/master_dataset.csv",
    low_memory=False
)

output_folder = Path(
    "D:/AIMAN/DSP/Dataset/RealData/eda_results"
)

output_folder.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", palette="Set2")

print("=" * 60)
print("MASTER DATASET - EXPLORATORY DATA ANALYSIS")
print("=" * 60)


# ============================================================
# 2. DATASET OVERVIEW
# ============================================================

print("\nDATASET OVERVIEW")
print("-" * 60)

print("Total Records:", f"{len(df):,}")
print("Total Columns:", len(df.columns))
print("Dataset Shape:", df.shape)

print("\nRecords by Source:")
print(df["source_dataset"].value_counts())

print("\nColumn Information:")
df.info()


# ============================================================
# 3. DATA QUALITY ANALYSIS
# ============================================================

print("\nDATA QUALITY ANALYSIS")
print("-" * 60)

missing = df.isnull().sum()

missing_summary = pd.DataFrame({
    "Missing Values": missing,
    "Missing Percentage": (
        missing / len(df) * 100
    ).round(2)
})

missing_summary = missing_summary[
    missing_summary["Missing Values"] > 0
].sort_values(
    by="Missing Percentage",
    ascending=False
)

print("\nMissing Values:")
print(missing_summary)

print("\nDuplicate Records:", df.duplicated().sum())

missing_summary.to_csv(
    output_folder / "data_quality_summary.csv"
)


# ============================================================
# 4. GRAPH 1 - SOURCE DISTRIBUTION
# ============================================================

source_counts = df["source_dataset"].value_counts()

plt.figure(figsize=(10, 6))

ax = sns.barplot(
    x=source_counts.index,
    y=source_counts.values
)

plt.title(
    "Record Distribution by Source Dataset",
    fontsize=14,
    fontweight="bold"
)

plt.xlabel("Source Dataset")
plt.ylabel("Number of Records")
plt.xticks(rotation=15, ha="right")

for container in ax.containers:
    ax.bar_label(
        container,
        labels=[f"{v:,.0f}" for v in source_counts.values],
        padding=3,
        fontsize=9
    )

plt.tight_layout()

plt.savefig(
    output_folder / "01_source_distribution.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()



# ============================================================
# 8. GRAPH 5 - ENGAGEMENT ANALYSIS BY SOURCE
# ============================================================

engagement_columns = [
    "likes",
    "comments",
    "retweets"
]

available_columns = [
    col for col in engagement_columns
    if col in df.columns and df[col].notna().any()
]

for col in available_columns:
    df[col] = pd.to_numeric(df[col], errors="coerce")

engagement_summary = (
    df.groupby("source_dataset")[available_columns]
    .mean()
)

print("\nMEAN ENGAGEMENT BY SOURCE")
print("-" * 60)
print(engagement_summary.round(2))

engagement_summary.to_csv(
    output_folder / "engagement_summary.csv"
)

plt.figure(figsize=(10, 6))

ax = engagement_summary.plot(
    kind="bar",
    figsize=(10, 6),
    width=0.75
)

plt.title(
    "Mean Engagement Metrics by Source",
    fontsize=14,
    fontweight="bold"
)

plt.xlabel("Source Dataset")
plt.ylabel("Mean Engagement")
plt.xticks(rotation=15, ha="right")
plt.legend(title="Engagement Metric")

plt.tight_layout()

plt.savefig(
    output_folder / "05_engagement_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# 5. GRAPH 2 - IT TOPIC DISTRIBUTION
# ============================================================

topic_data = (
    df["topic"]
    .dropna()
    .astype(str)
    .str.split(";")
    .explode()
    .str.strip()
)

topic_data = topic_data[topic_data != ""]

topic_counts = topic_data.value_counts()

plt.figure(figsize=(11, 7))

ax = sns.barplot(
    x=topic_counts.values,
    y=topic_counts.index
)

plt.title(
    "IT Topic Distribution - All Sources",
    fontsize=14,
    fontweight="bold"
)

plt.xlabel("Number of Records")
plt.ylabel("IT Topic")

for container in ax.containers:
    ax.bar_label(
        container,
        fmt="%.0f",
        padding=3
    )

plt.tight_layout()

plt.savefig(
    output_folder / "02_topic_distribution.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# 6. GRAPH 3 - CATEGORICAL SENTIMENT DISTRIBUTION
# ============================================================

sentiment_data = (
    df["sentiment"]
    .dropna()
    .astype(str)
    .str.strip()
)

sentiment_counts = sentiment_data.value_counts()

plt.figure(figsize=(8, 6))

ax = sns.barplot(
    x=sentiment_counts.index,
    y=sentiment_counts.values
)

plt.title(
    "Categorical Sentiment Distribution",
    fontsize=14,
    fontweight="bold"
)

plt.xlabel("Sentiment")
plt.ylabel("Number of Records")

for container in ax.containers:
    ax.bar_label(
        container,
        padding=3
    )

plt.tight_layout()

plt.savefig(
    output_folder / "03_sentiment_distribution.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# 7. GRAPH 4 - NUMERICAL SENTIMENT SCORE
# ============================================================

score_data = pd.to_numeric(
    df["sentiment_score"],
    errors="coerce"
).dropna()

plt.figure(figsize=(10, 6))

sns.histplot(
    score_data,
    bins=50,
    kde=False
)

plt.title(
    "Numerical Sentiment Score Distribution",
    fontsize=14,
    fontweight="bold"
)

plt.xlabel("Sentiment Score")
plt.ylabel("Frequency")

plt.tight_layout()

plt.savefig(
    output_folder / "04_sentiment_score.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# ============================================================
# 9. GRAPH 6 - TOP 20 FREQUENT WORDS
# ============================================================

stopwords = {
    "the", "and", "for", "are", "you", "with",
    "this", "that", "from", "have", "has", "was",
    "were", "will", "your", "our", "their", "they",
    "what", "how", "when", "where", "who", "why",
    "new", "now", "more", "via", "http", "https",
    "www", "com", "rt", "can", "using", "use",
    "about", "get", "one"
}

# Balanced sample: maximum 20,000 records per source

sampled_groups = []

for source, group in df.groupby("source_dataset"):

    sample_size = min(20000, len(group))

    sampled_groups.append(
        group.sample(
            n=sample_size,
            random_state=42
        )
    )

sampled_df = pd.concat(
    sampled_groups,
    ignore_index=True
)

# Combine sampled text

all_text = " ".join(
    sampled_df["clean_text"]
    .dropna()
    .astype(str)
)

# Extract words

words = re.findall(
    r"\b[a-z]{3,}\b",
    all_text.lower()
)

# Calculate word frequency using Pandas

word_counts = pd.Series(words).value_counts()

# Remove stopwords

word_counts = word_counts[
    ~word_counts.index.isin(stopwords)
]

# Select top 20 words

word_df = (
    word_counts.head(20)
    .rename_axis("Word")
    .reset_index(name="Frequency")
)

print("\nTOP 20 FREQUENT WORDS")
print("-" * 60)

print(word_df.to_string(index=False))

# Plot top 20 words

plt.figure(figsize=(11, 8))

ax = sns.barplot(
    data=word_df,
    x="Frequency",
    y="Word"
)

plt.title(
    "Top 20 Frequent Words - Balanced Source Sample",
    fontsize=14,
    fontweight="bold"
)

plt.xlabel("Frequency")
plt.ylabel("Word")

for container in ax.containers:
    ax.bar_label(
        container,
        padding=3
    )

plt.tight_layout()

plt.savefig(
    output_folder / "06_top_words.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# 10. EXPORT SUMMARY TABLES
# ============================================================

source_counts.to_csv(
    output_folder / "source_summary.csv"
)

topic_counts.to_csv(
    output_folder / "topic_summary.csv"
)

sentiment_counts.to_csv(
    output_folder / "sentiment_summary.csv"
)

word_df.to_csv(
    output_folder / "top_words_summary.csv",
    index=False
)


# ============================================================
# 11. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 60)
print("EDA COMPLETED SUCCESSFULLY")
print("=" * 60)

print("Total Records:", f"{len(df):,}")
print("Total Sources:", df["source_dataset"].nunique())

print(
    "Categorical Sentiment Records:",
    sentiment_data.count()
)

print(
    "Numerical Sentiment Score Records:",
    score_data.count()
)

print("\nGraphs and Summary Tables Saved To:")
print(output_folder)

print("=" * 60)


import pandas as pd
from pathlib import Path

# Load master dataset
data_folder = Path("D:/AIMAN/DSP/Dataset/RealData")
file_path = data_folder / "master_dataset.csv"

df = pd.read_csv(file_path, low_memory=False)

print("===================================")
print("SENTIMENT DATA AVAILABILITY")
print("===================================")

# 1. Sentiment availability by source
summary = df.groupby("source_dataset").agg(
    total_records=("post_id", "count"),
    labelled_sentiment=("sentiment", "count"),
    numerical_scores=("sentiment_score", "count")
)

print("\n1. Sentiment Availability by Source")
print(summary)

# 2. Categorical sentiment distribution
print("\n2. Categorical Sentiment Distribution")

labelled = df.dropna(subset=["sentiment"])

print(
    labelled.groupby(
        ["source_dataset", "sentiment"]
    ).size().to_string()
)

# 3. Numerical sentiment score statistics
print("\n3. Numerical Score Statistics")

scored = df.dropna(subset=["sentiment_score"])

print(
    scored.groupby("source_dataset")["sentiment_score"]
    .describe()
    .round(3)
)

# 4. Most frequent numerical scores
print("\n4. Most Frequent Numerical Scores")

print(
    scored["sentiment_score"]
    .value_counts()
    .head(20)
    .to_string()
)

# 5. Save summary
output_folder = data_folder / "eda_results"
output_folder.mkdir(parents=True, exist_ok=True)

summary.to_csv(
    output_folder / "sentiment_data_availability.csv"
)

print("\nSummary saved successfully.")
print("===================================")

data_folder = Path("D:/AIMAN/DSP/Dataset/RealData")
file_path = data_folder / "tweets-engagement-metrics.csv"

df = pd.read_csv(file_path, low_memory=False)

print("Sentiment and Klout relationship:")
print(
    df[["Sentiment", "Klout"]]
    .describe()
    .round(3)
)

print("\nSentiment score by Klout:")
print(
    df.groupby("Sentiment")["Klout"]
    .mean()
    .head(20)
)

print("\nSample records by sentiment score:")
print(
    df.groupby("Sentiment")["text"]
    .first()
    .head(20)
    .to_string()
)

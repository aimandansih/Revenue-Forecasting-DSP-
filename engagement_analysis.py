
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# ============================================================
# 1. DEFINE PATHS
# ============================================================

data_folder = Path("D:/AIMAN/DSP/Dataset/RealData")

input_path = data_folder / "master_dataset.csv"

output_folder = (
    data_folder / "eda_results" / "engagement_analysis"
)

output_folder.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. LOAD MASTER DATASET
# ============================================================

df = pd.read_csv(input_path, low_memory=False)

print("=" * 70)
print("SOCIAL MEDIA ENGAGEMENT ANALYSIS")
print("=" * 70)

print("\nMaster Dataset Shape:", df.shape)


# ============================================================
# 3. DEFINE AVAILABLE METRICS BY SOURCE
# ============================================================

source_metrics = {
    "tweets-engagement-metrics": [
        "likes",
        "retweets",
        "reach"
    ],
    "tweets_ai": [
        "likes",
        "comments",
        "retweets"
    ]
}

# Check required columns
required_columns = ["source_dataset"]

for metrics in source_metrics.values():
    required_columns.extend(metrics)

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )


# ============================================================
# 4. DESCRIPTIVE STATISTICS
# ============================================================

statistics = []

for source, metrics in source_metrics.items():

    source_df = df[
        df["source_dataset"] == source
    ]

    print("\n" + "=" * 70)
    print("DATASET SOURCE:", source)
    print("Total Records:", len(source_df))
    print("=" * 70)

    for metric in metrics:

        values = pd.to_numeric(
            source_df[metric],
            errors="coerce"
        ).dropna()

        if len(values) == 0:
            continue

        result = {
            "Source": source,
            "Metric": metric,
            "Available Records": len(values),
            "Mean": values.mean(),
            "Median": values.median(),
            "Standard Deviation": values.std(),
            "Minimum": values.min(),
            "Maximum": values.max()
        }

        statistics.append(result)

        print(f"\n{metric.upper()}")
        print("Available:", len(values))
        print("Mean:", round(values.mean(), 2))
        print("Median:", round(values.median(), 2))
        print("Standard Deviation:", round(values.std(), 2))
        print("Minimum:", values.min())
        print("Maximum:", values.max())


# Save descriptive statistics
stats_df = pd.DataFrame(statistics)

stats_path = (
    output_folder / "engagement_descriptive_statistics.csv"
)

stats_df.to_csv(stats_path, index=False)

print("\nDescriptive statistics saved:", stats_path)


# ============================================================
# 5. ORIGINAL HISTOGRAMS
# ============================================================

for source, metrics in source_metrics.items():

    source_df = df[
        df["source_dataset"] == source
    ]

    for metric in metrics:

        values = pd.to_numeric(
            source_df[metric],
            errors="coerce"
        ).dropna()

        if len(values) == 0:
            continue

        plt.figure(figsize=(8, 5))

        plt.hist(values, bins=50)

        plt.title(
            f"{metric.title()} Distribution - {source}"
        )
        plt.xlabel(metric.title())
        plt.ylabel("Frequency")

        plt.tight_layout()

        chart_path = output_folder / (
            f"{source}_{metric}_histogram.png"
        )

        plt.savefig(
            chart_path,
            dpi=300,
            bbox_inches="tight"
        )

        plt.close()

        print("Original histogram saved:", chart_path)


# ============================================================
# 6. LOG-TRANSFORMED HISTOGRAMS
# ============================================================

for source, metrics in source_metrics.items():

    source_df = df[
        df["source_dataset"] == source
    ]

    for metric in metrics:

        values = pd.to_numeric(
            source_df[metric],
            errors="coerce"
        ).dropna()

        if len(values) == 0:
            continue

        # Apply log(1 + x) transformation
        log_values = np.log1p(values)

        plt.figure(figsize=(8, 5))

        plt.hist(log_values, bins=50)

        plt.title(
            f"{metric.title()} Distribution (Log1p) - {source}"
        )
        plt.xlabel(f"Log(1 + {metric.title()})")
        plt.ylabel("Frequency")

        plt.tight_layout()

        chart_path = output_folder / (
            f"{source}_{metric}_log_histogram.png"
        )

        plt.savefig(
            chart_path,
            dpi=300,
            bbox_inches="tight"
        )

        plt.close()

        print("Log histogram saved:", chart_path)


# ============================================================
# 7. LOG-TRANSFORMED BOX PLOTS
# ============================================================

for source, metrics in source_metrics.items():

    source_df = df[
        df["source_dataset"] == source
    ]

    for metric in metrics:

        values = pd.to_numeric(
            source_df[metric],
            errors="coerce"
        ).dropna()

        if len(values) == 0:
            continue

        # Apply log(1 + x) transformation
        log_values = np.log1p(values)

        plt.figure(figsize=(8, 5))

        plt.boxplot(
            log_values,
            vert=False
        )

        plt.title(
            f"{metric.title()} Box Plot (Log1p) - {source}"
        )
        plt.xlabel(f"Log(1 + {metric.title()})")

        plt.tight_layout()

        chart_path = output_folder / (
            f"{source}_{metric}_log_boxplot.png"
        )

        plt.savefig(
            chart_path,
            dpi=300,
            bbox_inches="tight"
        )

        plt.close()

        print("Log box plot saved:", chart_path)


# ============================================================
# 8. ZERO-ENGAGEMENT ANALYSIS
# ============================================================

print("\n" + "=" * 70)
print("ZERO-ENGAGEMENT ANALYSIS")
print("=" * 70)

zero_results = []

for source, metrics in source_metrics.items():

    source_df = df[
        df["source_dataset"] == source
    ]

    print("\nDATASET SOURCE:", source)
    print("-" * 70)

    for metric in metrics:

        values = pd.to_numeric(
            source_df[metric],
            errors="coerce"
        ).dropna()

        total_available = len(values)

        zero_count = (values == 0).sum()

        non_zero_count = (
            total_available - zero_count
        )

        zero_percentage = (
            (zero_count / total_available) * 100
            if total_available > 0 else 0
        )

        result = {
            "Source": source,
            "Metric": metric,
            "Available Records": total_available,
            "Zero Values": zero_count,
            "Non-Zero Values": non_zero_count,
            "Zero Percentage (%)": zero_percentage
        }

        zero_results.append(result)

        print(f"\n{metric.upper()}")
        print("Available Records:", total_available)
        print("Zero Values:", zero_count)
        print("Non-Zero Values:", non_zero_count)
        print(
            "Zero Percentage:",
            round(zero_percentage, 2),
            "%"
        )


# Save zero-engagement results
zero_df = pd.DataFrame(zero_results)

zero_path = (
    output_folder / "zero_engagement_analysis.csv"
)

zero_df.to_csv(zero_path, index=False)

print("\nZero-engagement results saved:", zero_path)


# ============================================================
# 9. COMPLETION
# ============================================================

print("\n" + "=" * 70)
print("ENGAGEMENT ANALYSIS COMPLETED")
print("=" * 70)

print("\nOutput Files:")
print("1. Descriptive Statistics:", stats_path)
print("2. Zero Engagement Analysis:", zero_path)
print("3. Output Folder:", output_folder)

print("\nGenerated Visualizations:")
print("- Original histograms: 6")
print("- Log-transformed histograms: 6")
print("- Log-transformed box plots: 6")

print("\nAll analysis completed successfully.")

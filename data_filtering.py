
import pandas as pd
import re
from pathlib import Path

# ========================================================
# 1. DEFINE FOLDER PATHS
# ========================================================

data_folder = Path("D:/AIMAN/DSP/Dataset/RealData")

input_folder = data_folder / "cleaned"
output_folder = data_folder / "filtered"

output_folder.mkdir(parents=True, exist_ok=True)


# ========================================================
# 2. DEFINE IT KEYWORDS
# BROAD IT INDUSTRY
# ========================================================

it_keywords = {

    "Artificial Intelligence": [
        r"\bartificial intelligence\b",
        r"\bmachine learning\b",
        r"\bdeep learning\b",
        r"\bgenerative ai\b",
        r"\bchatgpt\b",
        r"\bneural network\b",
        r"\bcomputer vision\b",
        r"\bnatural language processing\b",
        r"\bai technology\b",
        r"\bai-powered\b",
        r"#ai\b",
        r"#artificialintelligence\b"
    ],

    "Cloud Computing": [
        r"\bcloud computing\b",
        r"\bcloud storage\b",
        r"\bcloud services\b",
        r"\bcloud infrastructure\b",
        r"\bcloud platform\b",
        r"\bcloud server\b",
        r"\bamazon web services\b",
        r"\baws\b",
        r"\bmicrosoft azure\b",
        r"\bgoogle cloud\b",
        r"\bkubernetes\b",
        r"\bserverless computing\b",
        r"\bcloud migration\b"
    ],

    "Cybersecurity": [
        r"\bcybersecurity\b",
        r"\bcyber security\b",
        r"\binformation security\b",
        r"\bdata breach\b",
        r"\bransomware\b",
        r"\bmalware\b",
        r"\bphishing\b",
        r"\bfirewall\b",
        r"\bnetwork security\b",
        r"\bzero trust\b",
        r"\bthreat detection\b",
        r"\bsecurity operations\b",
        r"\bvulnerability assessment\b"
    ],

    "Networking and IT Infrastructure": [
        r"\bcomputer network\b",
        r"\bnetwork infrastructure\b",
        r"\bdata center\b",
        r"\bdata centre\b",
        r"\bserver infrastructure\b",
        r"\bvirtualization\b",
        r"\bvirtualisation\b",
        r"\bhyperconverged\b",
        r"\brouter\b",
        r"\bnetwork switch\b",
        r"\bnetworking technology\b",
        r"\benterprise infrastructure\b",
        r"\bstorage infrastructure\b"
    ],

    "Software Development": [
        r"\bsoftware development\b",
        r"\bsoftware engineering\b",
        r"\bprogramming language\b",
        r"\bapplication development\b",
        r"\bsoftware application\b",
        r"\bweb development\b",
        r"\bmobile app development\b",
        r"\bapi development\b",
        r"\bsoftware testing\b",
        r"\bdevops\b",
        r"\bsource code\b",
        r"\bopen source software\b"
    ],

    "Data Analytics and Big Data": [
        r"\bdata analytics\b",
        r"\bdata analysis\b",
        r"\bbig data\b",
        r"\bdata science\b",
        r"\bdata mining\b",
        r"\bdata visualization\b",
        r"\bdata visualisation\b",
        r"\bbusiness intelligence\b",
        r"\bpower bi\b",
        r"\btableau\b",
        r"\bdata warehouse\b",
        r"\bdata engineering\b",
        r"\bpredictive analytics\b"
    ],

    "Digital Transformation": [
        r"\bdigital transformation\b",
        r"\bdigitalization\b",
        r"\bdigitalisation\b",
        r"\bdigital government\b",
        r"\bdigital services\b",
        r"\bdigital platform\b",
        r"\bdigital technology\b",
        r"\bdigital innovation\b",
        r"\bprocess automation\b",
        r"\brobotic process automation\b",
        r"\bsmart technology\b",
        r"\bindustry 4\.0\b"
    ],

    "Internet of Things": [
        r"\binternet of things\b",
        r"\biot\b",
        r"#iot\b",
        r"\bsmart devices\b",
        r"\bconnected devices\b",
        r"\bindustrial iot\b",
        r"\biot sensors\b",
        r"\biot platform\b"
    ]
}


# ========================================================
# 3. IDENTIFY IT TOPICS
# ========================================================

def identify_topics(text):

    if pd.isna(text):
        return []

    text = str(text).lower()

    matched_topics = []

    for topic, keywords in it_keywords.items():

        for keyword in keywords:

            if re.search(keyword, text):

                matched_topics.append(topic)
                break

    return matched_topics


# ========================================================
# 4. STANDARDIZE MSE TOPIC CATEGORIES
# ========================================================

topic_mapping = {

    "digital transformation": "Digital Transformation",

    "data analytics": "Data Analytics and Big Data",

    "data analytics and big data": "Data Analytics and Big Data",

    "cybersecurity": "Cybersecurity",

    "networking and infrastructure":
        "Networking and IT Infrastructure",

    "networking and it infrastructure":
        "Networking and IT Infrastructure",

    "cloud computing": "Cloud Computing",

    "artificial intelligence": "Artificial Intelligence",

    "software development": "Software Development",

    "it marketing": "IT Marketing"
}


def standardize_mse_topics(topic_value):

    if pd.isna(topic_value):
        return pd.NA

    original_topics = re.split(r"[,;]", str(topic_value))

    standardized_topics = []

    for topic in original_topics:

        topic = topic.strip().lower()

        if topic in topic_mapping:

            standardized = topic_mapping[topic]

            if standardized not in standardized_topics:
                standardized_topics.append(standardized)

        elif topic:

            standardized_topics.append(topic.title())

    return "; ".join(standardized_topics)


# ========================================================
# 5. PROCESS CLEANED DATASETS
# ========================================================

csv_files = list(input_folder.glob("*_cleaned.csv"))

print("Total Cleaned CSV Files:", len(csv_files))

for file in csv_files:

    print("\n" + "=" * 60)
    print("PROCESSING:", file.name)
    print("=" * 60)

    df = pd.read_csv(file)

    original_records = len(df)

    # ----------------------------------------------------
    # DATASET: MSE IT-FILTERED
    # ----------------------------------------------------

    if "MESocSentiment_IT_Filtered" in file.name:

        filtered_df = df.copy()

        filtered_df["topic"] = (
            filtered_df["topic"]
            .apply(standardize_mse_topics)
        )

        print("MSE IT dataset: Existing IT filtering retained.")

    # ----------------------------------------------------
    # DATASET: AI TWEETS AND ENGAGEMENT METRICS
    # ----------------------------------------------------

    else:

        detected_topics = df["text"].apply(identify_topics)

        mask = detected_topics.apply(len) > 0

        filtered_df = df.loc[mask].copy()

        filtered_df["topic"] = detected_topics[mask].apply(
            lambda topics: "; ".join(topics)
        )

    # ----------------------------------------------------
    # FILTERING SUMMARY
    # ----------------------------------------------------

    final_records = len(filtered_df)

    removed_records = original_records - final_records

    # ----------------------------------------------------
    # SAVE FILTERED DATASET
    # ----------------------------------------------------

    output_file = output_folder / file.name.replace(
        "_cleaned.csv",
        "_filtered.csv"
    )

    filtered_df.to_csv(
        output_file,
        index=False,
        encoding="utf-8-sig"
    )

    print("\n========== FILTERING SUMMARY ==========")

    print("Original Records:", original_records)
    print("Filtered Records:", final_records)
    print("Removed Records:", removed_records)

    print("\nIT Topic Distribution:")

    topic_counts = (
        filtered_df["topic"]
        .dropna()
        .str.split("; ")
        .explode()
        .value_counts()
    )

    print(topic_counts)

    print("\nSaved:", output_file)


# ========================================================
# 6. COMPLETION
# ========================================================

print("\n" + "=" * 60)
print("ALL DATASETS FILTERING COMPLETED")
print("=" * 60)

sample_size = min(30, len(df))
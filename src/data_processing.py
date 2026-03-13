import pandas as pd
import re


def clean_text(text):

    text = str(text).lower()

    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"[^a-zA-Z0-9\s]", "", text)
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def load_data(file_path):

    print("Loading dataset...")

    sample_df = pd.read_excel(
        file_path,
        sheet_name="Sample Data",
        header=1
    )

    raw_df = pd.read_excel(
        file_path,
        sheet_name="Raw Data for Classification",
        header=1
    )

    sample_df = sample_df.drop(columns=["Unnamed: 0"], errors="ignore")
    raw_df = raw_df.drop(columns=["Unnamed: 0"], errors="ignore")

    sample_df = sample_df.rename(columns={
        "Sample Message": "Message"
    })

    sample_df = sample_df.dropna(subset=["Message", "Category"])
    raw_df = raw_df.dropna(subset=["Message"])

    sample_df["Message"] = sample_df["Message"].apply(clean_text)
    raw_df["Message"] = raw_df["Message"].apply(clean_text)

    print("Sample dataset size:", sample_df.shape)
    print("Raw dataset size:", raw_df.shape)

    return sample_df, raw_df
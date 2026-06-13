import os
from datasets import load_dataset
from sklearn.model_selection import train_test_split
import pandas as pd

def load_bbc_data():
    """Load BBC News dataset from HuggingFace"""
    print("Downloading BBC News dataset...")
    dataset = load_dataset("SetFit/bbc-news")

    df = pd.DataFrame(dataset["train"])
    print(f"Total samples: {len(df)}")
    print(f"Categories: {df['label_text'].unique()}")
    print(f"\nDistribution:\n{df['label_text'].value_counts()}")

    label_map = {label: idx for idx, label in enumerate(sorted(df["label_text"].unique()))}
    df["label"] = df["label_text"].map(label_map)

    train_df, test_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df["label"])
    train_df, val_df = train_test_split(train_df, test_size=0.15, random_state=42, stratify=train_df["label"])

    print(f"\nTrain: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")

    os.makedirs("data", exist_ok=True)
    train_df.to_csv("data/train.csv", index=False)
    val_df.to_csv("data/val.csv", index=False)
    test_df.to_csv("data/test.csv", index=False)

    import json
    with open("data/label_map.json", "w") as f:
        json.dump(label_map, f, indent=2)

    print(f"Label map: {label_map}")
    return train_df, val_df, test_df, label_map

if __name__ == "__main__":
    load_bbc_data()
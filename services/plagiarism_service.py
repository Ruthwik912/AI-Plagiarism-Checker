import pickle
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "model.pkl"
VECTORIZER_PATH = BASE_DIR / "models" / "vectorizer.pkl"
DATASET_PATH = BASE_DIR / "dataset.txt"

model = None
vectorizer = None
dataset_df = None
_dataset_texts = None
_dataset_vectors = None


def load_model() -> None:
    global model, vectorizer, dataset_df, _dataset_texts, _dataset_vectors

    if model is not None and vectorizer is not None:
        return

    # Load model
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)

    with open(VECTORIZER_PATH, "rb") as f:
        vectorizer = pickle.load(f)

    # Load dataset
    dataset_df = pd.read_csv(DATASET_PATH, sep="\t", header=None)
    dataset_df.columns = ["text1", "text2", "label"]

    dataset_df = dataset_df.dropna()
    dataset_df["text1"] = dataset_df["text1"].astype(str)
    dataset_df["text2"] = dataset_df["text2"].astype(str)

    # 🔥 LIMIT DATASET (VERY IMPORTANT FOR SPEED)
    dataset_df = dataset_df.head(100)

    # Combine text
    _dataset_texts = (dataset_df["text1"] + " " + dataset_df["text2"]).tolist()

    # Precompute vectors
    _dataset_vectors = vectorizer.transform(_dataset_texts)

    # Save globally
    globals()["dataset_df"] = dataset_df
    globals()["_dataset_texts"] = _dataset_texts
    globals()["_dataset_vectors"] = _dataset_vectors


def predict(text: str) -> Dict[str, object]:
    load_model()

    # Vectorize input
    query_vec = vectorizer.transform([text])

    # 🔥 FAST similarity
    similarities = cosine_similarity(query_vec, _dataset_vectors)[0]

    # ML probabilities
    combined_texts = [text + " " + t for t in _dataset_texts]
    combined_vec = vectorizer.transform(combined_texts)
    probabilities = model.predict_proba(combined_vec)[:, 1]

    matches = []

    for i, (sim, prob) in enumerate(zip(similarities, probabilities)):
        if prob > 0.75 and sim > 0.2:
            matches.append({
                "sentence": dataset_df.iloc[i]["text2"],
                "similarity": float(sim),
                "confidence": float(prob),
            })

    # Sort top results
    matches = sorted(matches, key=lambda x: x["confidence"], reverse=True)[:3]

    return {
        "plagiarism": bool(matches),
        "matches": matches,
        "device": "cpu",
        "dataset_size": len(_dataset_texts),
    }
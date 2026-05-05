import os
import pandas as pd
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")
os.makedirs(MODEL_DIR, exist_ok=True)

# Load dataset
df = pd.read_csv("dataset.txt", sep="\t", header=None)
df.columns = ["text1", "text2", "label"]

df = df.dropna()
df["text1"] = df["text1"].astype(str)
df["text2"] = df["text2"].astype(str)

# Combine text
df["combined"] = df["text1"] + " " + df["text2"]

# Vectorization
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(df["combined"])
y = df["label"]

# Train model
model = LogisticRegression(max_iter=1000)
model.fit(X, y)

# Save model
with open(os.path.join(MODEL_DIR, "model.pkl"), "wb") as f:
    pickle.dump(model, f)

with open(os.path.join(MODEL_DIR, "vectorizer.pkl"), "wb") as f:
    pickle.dump(vectorizer, f)

print("✅ Model trained and saved to models/")
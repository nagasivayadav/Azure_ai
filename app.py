from collections import Counter
import re
import sys
import matplotlib.pyplot as plt
import nltk
from nltk.corpus import stopwords
from nltk.sentiment import SentimentIntensityAnalyzer
import pandas as pd

# 1. Setup NLTK resources
nltk.download("stopwords", quiet=True)
nltk.download("vader_lexicon", quiet=True)

# 2. Load your CSV file
FILE_PATH = sys.argv[1] if len(sys.argv) > 1 else "reviews_textanalysis.csv"
TEXT_COLUMN = "review_text"

try:
  df = pd.read_csv(FILE_PATH)
except FileNotFoundError:
  print(f"'{FILE_PATH}' not found.")
  if len(sys.argv) > 1:
    sys.exit(f"CSV file not found: {sys.argv[1]}")
  try:
    from google.colab import files
    print("Upload a CSV file below:")
    uploaded = files.upload()
    FILE_PATH = next(iter(uploaded))
    df = pd.read_csv(FILE_PATH)
  except ImportError:
    sys.exit(
      "Pass the CSV path as an argument, for example:\n"
      "python app.py reviews_textanalysis.csv"
    )

df = df.dropna(subset=[TEXT_COLUMN]).copy()
df[TEXT_COLUMN] = df[TEXT_COLUMN].astype(str)

# 3. Clean text and find top words
stop_words = set(stopwords.words("english"))


def clean_tokens(text):
  tokens = re.findall(r"\b[a-z]+\b", text.lower())
  return [t for t in tokens if t not in stop_words]


df["tokens"] = df[TEXT_COLUMN].apply(clean_tokens)
word_counts = Counter(word for tokens in df["tokens"] for word in tokens)

print(f"Loaded {len(df)} reviews across {df['product'].nunique()} products.")
print("Top 10 Words:", word_counts.most_common(10))
print("-" * 60)

# 4. Score sentiment using VADER
sia = SentimentIntensityAnalyzer()


def get_sentiment(text):
  score = sia.polarity_scores(text)["compound"]
  if score >= 0.05:
    return "Positive"
  elif score <= -0.05:
    return "Negative"
  return "Neutral"


df["compound"] = df[TEXT_COLUMN].apply(
    lambda t: sia.polarity_scores(t)["compound"]
)
df["sentiment"] = df[TEXT_COLUMN].apply(get_sentiment)

print(
    df[["review_id", "product", "rating", "sentiment", "review_text"]]
    .head(10)
    .to_string(index=False)
)
print("-" * 60)

# 5. Summary by Product (Average Rating vs. Sentiment Counts)
summary = df.groupby("product").agg(
    total_reviews=("review_id", "count"),
    avg_rating=("rating", "mean"),
    avg_sentiment_score=("compound", "mean"),
)
print("\nProduct Summary:")
print(summary.round(2))

# 6. Visualize Overall Sentiment & Sentiment by Product
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

# Plot 1: Overall Sentiment Counts
order = ["Positive", "Negative", "Neutral"]
counts = df["sentiment"].value_counts().reindex(order, fill_value=0)
counts.plot(
    kind="bar",
    ax=axes[0],
    color=["#4CAF50", "#F44336", "#9E9E9E"],
    title="Overall Review Sentiment",
)
axes[0].set_xlabel("Sentiment")
axes[0].set_ylabel("Count")
axes[0].tick_params(axis="x", rotation=0)

# Plot 2: Sentiment Breakdown per Product
product_sentiment = pd.crosstab(df["product"], df["sentiment"]).reindex(
    columns=order, fill_value=0
)
product_sentiment.plot(
    kind="bar",
    stacked=True,
    ax=axes[1],
    color=["#4CAF50", "#F44336", "#9E9E9E"],
    title="Sentiment by Product",
)
axes[1].set_xlabel("Product")
axes[1].set_ylabel("Count")
axes[1].tick_params(axis="x", rotation=20)

plt.tight_layout()
plt.show()
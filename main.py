# ============================================================
# INSINCERE QUESTION CLASSIFICATION (QUORA)
# ============================================================

import pandas as pd
import numpy as np
import re
import nltk
import seaborn as sns

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from nltk.corpus import stopwords

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

import joblib
import os
import time


# ============================================================
# 1. DOWNLOAD NLTK DATA
# ============================================================

print("Downloading NLTK stopwords...")

nltk.download("stopwords", quiet=True)

stop_words = set(
    stopwords.words("english")
)


# ============================================================
# 2. DATA LOADING
# ============================================================

file_name = "train.csv"

if os.path.exists(file_name):

    print(f"\nLoading dataset from {file_name}...")

    df = pd.read_csv(
        file_name,
        on_bad_lines="skip"
    )

    # Use 100,000 samples for training
    # This keeps the experiment manageable while
    # using a much larger portion of the dataset.
    df = df.sample(
        min(100000, len(df)),
        random_state=42
    )

    print(
        f"Dataset Loaded: {df.shape[0]} samples"
    )

else:

    print("\nUsing sample dataset instead.")

    data = {
        "question_text": [
            "Why are Muslims so violent?",
            "What is the best way to learn Python?",
            "Is feminism destroying society?",
            "How to cook pasta perfectly?",
            "Are Indians the smartest people?",
            "What causes earthquakes?",
            "Why do politicians lie so much?",
            "How to improve English skills?",
            "Why are Americans so fat?",
            "Is there life after death?"
        ],

        "target": [
            1, 0, 1, 0, 1,
            0, 1, 0, 1, 0
        ]
    }

    df = pd.DataFrame(data)

    print(
        f"Sample Dataset Loaded: {df.shape[0]} samples"
    )


# ============================================================
# 3. CHECK DATASET
# ============================================================

print("\nDataset columns:")

print(
    df.columns.tolist()
)

print("\nClass distribution:")

print(
    df["target"].value_counts()
)

print("\nClass distribution percentage:")

print(
    (df["target"].value_counts(normalize=True) * 100).round(2)
)


# ============================================================
# 4. TEXT CLEANING
# ============================================================

def clean_text(text):

    # Convert to string
    text = str(text)

    # Convert to lowercase
    text = text.lower()

    # Remove URLs
    text = re.sub(
        r"http\S+|www\S+|https\S+",
        "",
        text
    )

    # Keep only alphabets and spaces
    text = re.sub(
        r"[^a-z\s]",
        "",
        text
    )

    # Remove extra spaces
    text = re.sub(
        r"\s+",
        " ",
        text
    ).strip()

    # Remove stopwords
    text = " ".join(
        word
        for word in text.split()
        if word not in stop_words
    )

    return text


print("\nCleaning text data...")

df["clean_text"] = df[
    "question_text"
].apply(clean_text)


# Remove empty rows after cleaning

df = df[
    df["clean_text"].str.strip() != ""
].copy()


# ============================================================
# 5. TRAIN / TEST SPLIT
# ============================================================

print("\nSplitting dataset...")

X_train, X_test, y_train, y_test = train_test_split(
    df["clean_text"],
    df["target"],
    test_size=0.20,
    random_state=42,
    stratify=df["target"]
)

print(
    f"Training samples: {len(X_train)}"
)

print(
    f"Testing samples : {len(X_test)}"
)


# ============================================================
# 6. TF-IDF VECTORIZATION
# ============================================================

print("\nApplying TF-IDF vectorization...")

vectorizer = TfidfVectorizer(
    max_features=8000,
    ngram_range=(1, 2)
)

X_train_tfidf = vectorizer.fit_transform(
    X_train
)

X_test_tfidf = vectorizer.transform(
    X_test
)

print(
    f"TF-IDF feature count: "
    f"{X_train_tfidf.shape[1]}"
)


# ============================================================
# 7. MODEL TRAINING
# ============================================================

results = []


def evaluate_model(
    name,
    model,
    X_train,
    y_train,
    X_test,
    y_test
):

    print("\n")
    print("=" * 60)
    print(f"Training {name}...")
    print("=" * 60)

    start_time = time.time()

    # Train
    model.fit(
        X_train,
        y_train
    )

    train_time = round(
        time.time() - start_time,
        2
    )

    # Predict
    y_pred = model.predict(
        X_test
    )

    # Metrics
    accuracy = (
        accuracy_score(
            y_test,
            y_pred
        ) * 100
    )

    precision = (
        precision_score(
            y_test,
            y_pred,
            zero_division=0
        ) * 100
    )

    recall = (
        recall_score(
            y_test,
            y_pred,
            zero_division=0
        ) * 100
    )

    f1 = (
        f1_score(
            y_test,
            y_pred,
            zero_division=0
        ) * 100
    )

    # Confusion matrix
    cm = confusion_matrix(
        y_test,
        y_pred
    )

    tn, fp, fn, tp = cm.ravel()

    # Save results
    results.append({
        "name": name,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "fp": fp,
        "fn": fn,
        "train_time": train_time
    })

    # Print results
    print(
        f"Accuracy        : {accuracy:.2f}%"
    )

    print(
        f"Precision       : {precision:.2f}%"
    )

    print(
        f"Recall          : {recall:.2f}%"
    )

    print(
        f"F1-Score        : {f1:.2f}%"
    )

    print(
        f"False Positives : {fp}"
    )

    print(
        f"False Negatives : {fn}"
    )

    print(
        f"Training Time   : {train_time}s"
    )


# ============================================================
# 8. INITIALIZE MODELS
# ============================================================

logistic_regression = LogisticRegression(
    max_iter=300,
    class_weight="balanced",
    random_state=42
)

random_forest = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1,
    class_weight="balanced"
)

light_neural_network = MLPClassifier(
    hidden_layer_sizes=(64,),
    max_iter=20,
    random_state=42
)


# ============================================================
# 9. TRAIN LOGISTIC REGRESSION
# ============================================================

evaluate_model(
    "Logistic Regression",
    logistic_regression,
    X_train_tfidf,
    y_train,
    X_test_tfidf,
    y_test
)


# ============================================================
# 10. TRAIN RANDOM FOREST
# ============================================================

evaluate_model(
    "Random Forest",
    random_forest,
    X_train_tfidf,
    y_train,
    X_test_tfidf,
    y_test
)


# ============================================================
# 11. TRAIN LIGHT NEURAL NETWORK
# ============================================================

evaluate_model(
    "Light Neural Network",
    light_neural_network,
    X_train_tfidf,
    y_train,
    X_test_tfidf,
    y_test
)


# ============================================================
# 12. PERFORMANCE SUMMARY
# ============================================================

print("\n")

print("=" * 100)
print("MODEL PERFORMANCE SUMMARY")
print("=" * 100)

print(
    f"{'Model':<25}"
    f"{'Accuracy':<12}"
    f"{'Precision':<12}"
    f"{'Recall':<12}"
    f"{'F1-Score':<12}"
    f"{'FP':<8}"
    f"{'FN':<8}"
    f"{'Time':<10}"
)

print("-" * 100)

for result in results:

    print(
        f"{result['name']:<25}"
        f"{result['accuracy']:.2f}%"
        f"{'':<6}"
        f"{result['precision']:.2f}%"
        f"{'':<6}"
        f"{result['recall']:.2f}%"
        f"{'':<6}"
        f"{result['f1']:.2f}%"
        f"{'':<6}"
        f"{result['fp']:<8}"
        f"{result['fn']:<8}"
        f"{result['train_time']:<10}"
    )


# ============================================================
# 13. MODEL PERFORMANCE GRAPH
# ============================================================

models_list = [
    result["name"]
    for result in results
]

x = np.arange(
    len(models_list)
)

bar_width = 0.2

accuracy_values = [
    result["accuracy"]
    for result in results
]

precision_values = [
    result["precision"]
    for result in results
]

recall_values = [
    result["recall"]
    for result in results
]

f1_values = [
    result["f1"]
    for result in results
]


plt.figure(
    figsize=(12, 6)
)

plt.bar(
    x - 1.5 * bar_width,
    accuracy_values,
    width=bar_width,
    label="Accuracy"
)

plt.bar(
    x - 0.5 * bar_width,
    precision_values,
    width=bar_width,
    label="Precision"
)

plt.bar(
    x + 0.5 * bar_width,
    recall_values,
    width=bar_width,
    label="Recall"
)

plt.bar(
    x + 1.5 * bar_width,
    f1_values,
    width=bar_width,
    label="F1-Score"
)

plt.xticks(
    x,
    models_list,
    rotation=15
)

plt.ylabel(
    "Score (%)"
)

plt.xlabel(
    "Machine Learning Model"
)

plt.title(
    "Model Performance Comparison"
)

plt.ylim(
    0,
    100
)

plt.legend()

plt.tight_layout()

plt.savefig(
    "model_performance.png",
    dpi=300
)

plt.close()


# ============================================================
# 14. SELECT BEST MODEL
# ============================================================

best_model_result = max(
    results,
    key=lambda x: x["f1"]
)

best_model_name = (
    best_model_result["name"]
)


model_dictionary = {

    "Logistic Regression":
        logistic_regression,

    "Random Forest":
        random_forest,

    "Light Neural Network":
        light_neural_network
}


chosen_model = model_dictionary[
    best_model_name
]


print("\n")

print("=" * 60)
print("BEST MODEL")
print("=" * 60)

print(
    f"Best Performing Model: "
    f"{best_model_name}"
)

print(
    f"F1-Score: "
    f"{best_model_result['f1']:.2f}%"
)


# ============================================================
# 15. CONFUSION MATRIX
# ============================================================

y_pred_best = chosen_model.predict(
    X_test_tfidf
)

cm = confusion_matrix(
    y_test,
    y_pred_best
)


plt.figure(
    figsize=(6, 5)
)

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Greens",
    xticklabels=[
        "Sincere",
        "Insincere"
    ],
    yticklabels=[
        "Sincere",
        "Insincere"
    ]
)

plt.xlabel(
    "Predicted Label"
)

plt.ylabel(
    "True Label"
)

plt.title(
    f"Confusion Matrix - {best_model_name}"
)

plt.tight_layout()

plt.savefig(
    "confusion_matrix.png",
    dpi=300
)

plt.close()


# ============================================================
# 16. LOGISTIC REGRESSION FEATURE IMPORTANCE
# ============================================================

feature_names = np.array(
    vectorizer.get_feature_names_out()
)

coefs = logistic_regression.coef_[0]


top_positive_indices = np.argsort(
    coefs
)[-10:]


top_negative_indices = np.argsort(
    coefs
)[:10]


plt.figure(
    figsize=(10, 6)
)

plt.barh(
    feature_names[top_negative_indices],
    coefs[top_negative_indices],
    color="red",
    label="Sincere"
)

plt.barh(
    feature_names[top_positive_indices],
    coefs[top_positive_indices],
    color="green",
    label="Insincere"
)

plt.title(
    "Top Features - Logistic Regression"
)

plt.xlabel(
    "Coefficient Weight"
)

plt.ylabel(
    "Feature"
)

plt.legend()

plt.tight_layout()

plt.savefig(
    "logistic_regression_features.png",
    dpi=300
)

plt.close()


# ============================================================
# 17. RANDOM FOREST FEATURE IMPORTANCE
# ============================================================

importances = (
    random_forest.feature_importances_
)

indices = np.argsort(
    importances
)[-15:]


plt.figure(
    figsize=(10, 6)
)

plt.barh(
    feature_names[indices],
    importances[indices],
    color="teal"
)

plt.title(
    "Top 15 Important Features - Random Forest"
)

plt.xlabel(
    "Importance Score"
)

plt.tight_layout()

plt.savefig(
    "random_forest_features.png",
    dpi=300
)

plt.close()


# ============================================================
# 18. NEURAL NETWORK FEATURE IMPORTANCE
# ============================================================

input_weights = (
    light_neural_network.coefs_[0]
)

mean_abs_weights = np.mean(
    np.abs(input_weights),
    axis=1
)

indices = np.argsort(
    mean_abs_weights
)[-15:]


plt.figure(
    figsize=(10, 6)
)

plt.barh(
    feature_names[indices],
    mean_abs_weights[indices],
    color="purple"
)

plt.title(
    "Top 15 Important Features - Light Neural Network"
)

plt.xlabel(
    "Average Absolute Weight"
)

plt.tight_layout()

plt.savefig(
    "neural_network_features.png",
    dpi=300
)

plt.close()


# ============================================================
# 19. CLASSIFICATION REPORT
# ============================================================

print("\n")

print("=" * 60)
print("DETAILED CLASSIFICATION REPORT")
print("=" * 60)

print(
    classification_report(
        y_test,
        y_pred_best,
        target_names=[
            "Sincere",
            "Insincere"
        ]
    )
)


# ============================================================
# 20. SAVE MODEL
# ============================================================

joblib.dump(
    chosen_model,
    "best_quora_model.pkl"
)

joblib.dump(
    vectorizer,
    "tfidf_vectorizer.pkl"
)


# Save preprocessing information too

joblib.dump(
    {
        "stop_words": stop_words,
        "cleaning": "lowercase + URL removal + non-alphabet removal + stopword removal"
    },
    "preprocessing_info.pkl"
)


# ============================================================
# 21. FINAL MESSAGE
# ============================================================

print("\n")

print("=" * 60)
print("FILES SAVED")
print("=" * 60)

print(
    f"Best Model: {best_model_name}"
)

print(
    "Saved: best_quora_model.pkl"
)

print(
    "Saved: tfidf_vectorizer.pkl"
)

print(
    "Saved: preprocessing_info.pkl"
)

print(
    "Saved: model_performance.png"
)

print(
    "Saved: confusion_matrix.png"
)

print(
    "Saved: logistic_regression_features.png"
)

print(
    "Saved: random_forest_features.png"
)

print(
    "Saved: neural_network_features.png"
)

print(
    "\nTraining, Evaluation and Visualization "
    "Completed Successfully!"
)
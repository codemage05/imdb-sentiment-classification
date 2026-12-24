"""Select a classifier on validation reviews and score it once on a test split."""
import argparse
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform
from time import perf_counter

import joblib
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

from src.data_loader import load_data
from src.features import get_vectorizer
from src.preprocessing import preprocess_text

SEED = 20261224
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/raw/movie_reviews.csv"


def split_reviews(df):
    df = df[["review", "sentiment"]].copy()
    if df.isna().any().any() or set(df.sentiment) != {"negative", "positive"}:
        raise ValueError("Expected complete reviews and both binary sentiment labels")
    df["text"] = df.review.map(preprocess_text)
    df["label"] = df.sentiment.map({"positive": 1, "negative": 0})
    df = df[df.text.ne("")].copy()
    # Exclude contradictory labels, then retain one row per normalised review.
    df = df[df.groupby("text").label.transform("nunique").eq(1)].drop_duplicates("text")
    learn, test = train_test_split(df, test_size=0.2, stratify=df.label, random_state=SEED)
    train, valid = train_test_split(learn, test_size=0.25, stratify=learn.label, random_state=SEED)
    return train, valid, test


def run(path=DATA, output=ROOT / "results", save_model=False):
    raw = load_data(path)
    train, valid, test = split_reviews(raw)
    candidates = {
        "Logistic regression": LogisticRegression(max_iter=1000, random_state=SEED),
        "Linear SVM": LinearSVC(random_state=SEED, max_iter=5000),
        "Multinomial naive Bayes": MultinomialNB(),
        "Random forest": RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=2),
    }
    vect = get_vectorizer()
    x_train = vect.fit_transform(train.text)
    x_valid = vect.transform(valid.text)
    validation = {}
    for name, candidate in candidates.items():
        start = perf_counter()
        candidate.fit(x_train, train.label)
        elapsed = perf_counter() - start
        pred = candidate.predict(x_valid)
        validation[name] = {"accuracy": accuracy_score(valid.label, pred),
                            "macro_f1": f1_score(valid.label, pred, average="macro"),
                            "fit_seconds": round(elapsed, 3)}
        print(name, validation[name], flush=True)

    winner = max(validation, key=lambda n: validation[n]["macro_f1"])
    refit = pd.concat([train, valid])
    model = clone(candidates[winner])
    start = perf_counter()
    model.fit(vect.fit_transform(refit.text), refit.label)
    seconds = perf_counter() - start
    x_test = vect.transform(test.text)
    y = test.label
    pred = model.predict(x_test)
    score = (model.decision_function(x_test) if hasattr(model, "decision_function")
             else model.predict_proba(x_test)[:, 1])
    matrix = confusion_matrix(y, pred, labels=[0, 1])
    result = {
        "seed": SEED, "csv_sha256": sha256(Path(path).read_bytes()).hexdigest(),
        "rows": len(raw), "train": len(train), "validation": len(valid), "test": len(test),
        "validation_models": validation, "selected_by_macro_f1": winner,
        "test_metrics": {"accuracy": accuracy_score(y, pred),
                         "macro_f1": f1_score(y, pred, average="macro"),
                         "positive_precision": precision_score(y, pred, zero_division=0),
                         "positive_recall": recall_score(y, pred, zero_division=0),
                         "roc_auc": roc_auc_score(y, score),
                         "confusion_actual_rows_negative_first": matrix.tolist()},
        "refit_with_vectorizer_seconds": round(seconds, 3),
        "python": platform.python_version(),
        "packages": {k: version(k) for k in ["numpy", "pandas", "scipy", "scikit-learn", "joblib"]},
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    if save_model:
        joblib.dump((vect, model), output / "selected.joblib")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    parser.add_argument("--save-model", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(args.csv, args.output, args.save_model), indent=2))

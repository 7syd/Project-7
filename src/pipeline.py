import os
import joblib
import pandas as pd

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

from src.preprocessing import clean_text
from src.features import create_tfidf_vectorizer


def train_pipeline(df, model_dir="../models"):

    # 1. Clean the tweet text
    data = df.copy()
    data["cleaned_text"] = data["text"].apply(clean_text)

    X = data["cleaned_text"]
    y = data["target"]

    # 2. Split data while preventing duplicate text leakage
    splitter = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    train_idx, test_idx = next(
        splitter.split(X, y, groups=X)
    )

    X_train = X.iloc[train_idx]
    X_test = X.iloc[test_idx]

    y_train = y.iloc[train_idx]
    y_test = y.iloc[test_idx]

    # 3. Select threshold using a validation split
    validation_splitter = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=21
    )

    inner_train_idx, val_idx = next(
        validation_splitter.split(
            X_train,
            y_train,
            groups=X_train
        )
    )

    X_inner_train = X_train.iloc[inner_train_idx]
    X_val = X_train.iloc[val_idx]

    y_inner_train = y_train.iloc[inner_train_idx]
    y_val = y_train.iloc[val_idx]

    validation_tfidf = create_tfidf_vectorizer()

    X_inner_train_tfidf = validation_tfidf.fit_transform(
        X_inner_train
    )

    X_val_tfidf = validation_tfidf.transform(X_val)

    validation_model = LogisticRegression(
        C=1,
        max_iter=1000,
        class_weight="balanced",
        random_state=42
    )

    validation_model.fit(
        X_inner_train_tfidf,
        y_inner_train
    )

    val_probabilities = validation_model.predict_proba(
        X_val_tfidf
    )[:, 1]

    thresholds = [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]

    threshold_scores = {}

    for threshold in thresholds:
        predictions = (val_probabilities >= threshold).astype(int)

        threshold_scores[threshold] = f1_score(
            y_val,
            predictions
        )

    best_threshold = max(
        threshold_scores,
        key=threshold_scores.get
    )

    # 4. Train final model using the complete training split
    tfidf = create_tfidf_vectorizer()

    X_train_tfidf = tfidf.fit_transform(X_train)
    X_test_tfidf = tfidf.transform(X_test)

    model = LogisticRegression(
        C=1,
        max_iter=1000,
        class_weight="balanced",
        random_state=42
    )

    model.fit(X_train_tfidf, y_train)

    # 5. Save model artifacts
    os.makedirs(model_dir, exist_ok=True)

    joblib.dump(
        model,
        os.path.join(model_dir, "disaster_model.pkl")
    )

    joblib.dump(
        tfidf,
        os.path.join(model_dir, "tfidf_vectorizer.pkl")
    )

    joblib.dump(
        best_threshold,
        os.path.join(model_dir, "classification_threshold.pkl")
    )

    return model, tfidf, best_threshold, X_test_tfidf, y_test
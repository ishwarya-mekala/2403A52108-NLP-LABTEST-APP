import pandas as pd
from joblib import dump
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from model import MODEL_PATH, tokenizer_with_stemmer


def train_and_save_model() -> None:
    """
    Train TF-IDF + Logistic Regression model on the cyberbullying dataset
    and save it to disk so the Streamlit app can load it.
    """

    df = pd.read_csv("data/cyberbullying_small.csv")
    df = df.dropna(subset=["text", "label"])

    X = df["text"].astype(str)
    y = df["label"].astype(str)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    vectorizer = TfidfVectorizer(
        tokenizer=tokenizer_with_stemmer,
        lowercase=False,
        stop_words="english",
        ngram_range=(1, 2),
        min_df=1,
    )

    clf = LogisticRegression(max_iter=1000)

    model = Pipeline(
        steps=[
            ("tfidf", vectorizer),
            ("clf", clf),
        ]
    )

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    report = classification_report(y_test, y_pred)
    print("Evaluation on hold-out set:")
    print(report)

    dump(model, MODEL_PATH)
    print(f"Saved trained model to {MODEL_PATH}")


if __name__ == "__main__":
    train_and_save_model()


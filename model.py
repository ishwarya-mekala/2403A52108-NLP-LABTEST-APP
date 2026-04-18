import re
from typing import List, Optional, Tuple

from joblib import load
from nltk.stem import PorterStemmer
from sklearn.pipeline import Pipeline


MODEL_PATH = "cyberbullying_model.joblib"


def load_trained_model() -> Pipeline:
    """
    Load a previously trained TF-IDF + Logistic Regression model.

    The model file is created by running train_model.py.
    """
    return load(MODEL_PATH)


def custom_tokenizer(text: str, stemmer: PorterStemmer) -> List[str]:
    """
    Lowercase, tokenize, remove short tokens and apply stemming.

    This is defined here so train_model.py and any future code can
    share the exact same preprocessing.
    """
    text = text.lower()
    tokens = re.findall(r"[a-zA-Z']+", text)
    tokens = [stemmer.stem(tok) for tok in tokens if len(tok) > 2]
    return tokens


_STEMMER = PorterStemmer()


def tokenizer_with_stemmer(text: str) -> List[str]:
    """
    Tokenizer wrapper using a global stemmer.

    Defined at module level so it can be pickled inside a scikit-learn Pipeline.
    """
    return custom_tokenizer(text, _STEMMER)


def predict_text(model: Pipeline, text: str) -> Tuple[Optional[str], Optional[float]]:
    """
    Run prediction on a single text and return (label, probability_of_cyberbullying).
    """
    if not text or not text.strip():
        return None, None

    proba = model.predict_proba([text])[0]
    classes = model.classes_

    if "cyberbullying" in classes:
        idx = list(classes).index("cyberbullying")
    else:
        idx = proba.argmax()

    cyberbullying_prob = float(proba[idx])
    predicted_label = model.predict([text])[0]
    return predicted_label, cyberbullying_prob


# Cyberbullying Detection (TF-IDF + Logistic Regression)

This project is a small NLP web application that detects **cyberbullying** in short online messages.

## Files

- `data/cyberbullying_small.csv` – small labelled dataset (cyberbullying / non_cyberbullying)
- `train_model.py` – trains TF-IDF + Logistic Regression and saves `cyberbullying_model.joblib`
- `model.py` – loads the saved model and exposes `predict_text`
- `app.py` – Streamlit app UI that calls the trained model
- `requirements.txt` – Python dependencies

## How to run locally

```bash
pip install -r requirements.txt
python train_model.py   # trains and saves model once
streamlit run app.py    # launches web app
```

## Deployment (Streamlit Cloud)

1. Push all files (including `cyberbullying_model.joblib`) to GitHub.
2. On Streamlit Cloud, create a new app pointing to `app.py`.
3. The app will load the saved model and be ready to use.


import streamlit as st
from model import load_trained_model, predict_text


def main():
    st.set_page_config(
        page_title="Cyberbullying Detection (TF-IDF)",
        page_icon="🛡️",
        layout="centered",
    )

    st.markdown(
        """
<style>
.stApp {
    background-color: #eaf2ff;
}
.main .block-container {
    max-width: 850px;
    padding-top: 1.8rem;
    padding-bottom: 2rem;
}
h1, h2, h3 {
    color: #0f2d52;
}
.intro-box {
    background: #ffffff;
    border: 1px solid #d3deee;
    border-left: 5px solid #0f4c81;
    border-radius: 10px;
    padding: 0.9rem 1rem;
    margin-bottom: 1rem;
    color: #1f334d;
}
.stTextArea textarea {
    border: 1px solid #c5d3e6 !important;
    border-radius: 8px !important;
    background-color: #ffffff !important;
}
.stButton > button {
    width: 100%;
    background: #0f4c81 !important;
    color: #ffffff !important;
    border: 1px solid #0f4c81 !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
}
.stButton > button:hover {
    background: #0b3a63 !important;
    border-color: #0b3a63 !important;
}
div[data-testid="stExpander"] {
    border: 1px solid #d3deee;
    border-radius: 8px;
    background: #ffffff;
}
</style>
        """,
        unsafe_allow_html=True,
    )

    st.title("🛡️ Cyberbullying Detection")
    st.markdown(
        """
<div class="intro-box">
This mini app uses **TF-IDF + Logistic Regression** to detect whether a short
online message is **cyberbullying** or **non-cyberbullying**.

The model is trained on a small, curated dataset and is **for educational use only**.
</div>
        """
        ,
        unsafe_allow_html=True,
    )

    @st.cache_resource(show_spinner=True)
    def _load_model_for_app():
        return load_trained_model()

    with st.spinner("Loading trained model..."):
        model = _load_model_for_app()

    st.subheader("Try it out")
    user_text = st.text_area(
        "Enter a social media comment, chat message, or post:",
        height=150,
        placeholder="Example: You are such a loser, nobody likes you",
    )
    
    if st.button("Predict"):
        label, prob = predict_text(model, user_text)
        if label is None:
            st.warning("Please enter some text before predicting.")
        else:
            is_cyberbullying = label == "cyberbullying"
            prob_percent = prob * 100 if prob is not None else None

            if is_cyberbullying:
                st.error(
                    f"Prediction: **Cyberbullying** "
                    f"({prob_percent:.1f}% confidence)" if prob_percent is not None else
                    "Prediction: **Cyberbullying**"
                )
            else:
                st.success(
                    f"Prediction: **Non-cyberbullying** "
                    f"({prob_percent:.1f}% confidence)" if prob_percent is not None else
                    "Prediction: **Non-cyberbullying**"
                )

    with st.expander("Model details and limitations"):
        st.markdown(
            """
**Pipeline**
- Lowercasing, regex tokenization
- Stopword removal (English)
- Stemming (PorterStemmer)
- TF‑IDF features (unigrams + bigrams)
- Logistic Regression classifier

**Limitation**: The dataset is small and partly synthetic, so the model may not
generalize well to diverse real‑world online abuse.
            """
        )


if __name__ == "__main__":
    main()

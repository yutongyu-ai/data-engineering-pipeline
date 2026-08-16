import os
import sys
import requests

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT_DIR)

import streamlit as st


st.set_page_config(page_title="⭐ Rating Predictor", layout="centered")

st.title("⭐ Review Rating Predictor")
st.write("BERT + LLM Hybrid System")

st.markdown("## Review Input")

review = st.text_area(
    "",
    placeholder="Write your review here...",
    height=150
)

# ---------------- BUTTON ----------------
if st.button("Predict"):

    if not review.strip():
        st.warning("Please enter a review.")
        st.stop()

    # loading state
    with st.spinner("Analyzing review... 🤖"):
        try:
            response = requests.post(
                "http://localhost:8000/predict",
                json={"text": review}
            )
            result = response.json()

        except Exception as e:
            st.error(f"Pipeline failed: {e}")
            st.stop()

    st.divider()

    # ---------------- RESULT ----------------
    st.markdown("## Prediction Result")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Rating", result["rating"])

    with col2:
        st.metric("Confidence", f"{result['confidence']:.2f}")

    with col3:
        st.metric("Strategy", result["strategy"])

    st.divider()

    # ---------------- DETAILS (CLEAN UI) ----------------
    st.markdown("## Explanation")

    details = result.get("details", {})

    sentiment = details.get("sentiment", "N/A")
    key_points = details.get("key_points", [])
    explanation = details.get("explanation", "No explanation available")

    # ---------------- Sentiment badge ----------------
    if sentiment == "positive":
        st.markdown("🟢 **Sentiment:** Positive")
    elif sentiment == "negative":
        st.markdown("🔴 **Sentiment:** Negative")
    else:
        st.markdown("🟡 **Sentiment:** Neutral")

    # ---------------- Key Points ----------------
    st.markdown("### Key Points")

    if key_points:
        for point in key_points:
            st.markdown(f"""
            - {point}
            """)
    else:
        st.write("No key points found.")

    # ---------------- Explanation card ----------------
    st.markdown("### Explanation")

    st.markdown(
        f"""
        <div style="
            background-color: #f8f9fb;
            padding: 16px;
            border-radius: 12px;
            border: 1px solid #e6e6e6;
            line-height: 1.6;
        ">
            {explanation}
        </div>
        """,
        unsafe_allow_html=True
    )

    st.divider()

    # ---------------- DEBUG (optional) ----------------
    with st.expander("Raw JSON (Debug)"):
        st.json(result)
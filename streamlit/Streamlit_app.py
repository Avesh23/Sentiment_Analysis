# ──────────────────────────────────────────
#  streamlit_app.py  —  Sentiment Analysis UI
#
#  RUN:
#      streamlit run streamlit_app.py
# ──────────────────────────────────────────

import streamlit as st
import requests

API_URL = "http://localhost:8000/predict"

st.set_page_config(
    page_title = "Sentiment Analyser",
    page_icon  = "🧠",
    layout     = "centered"
)

# ─────────────────────────────────────────
# Header
# ─────────────────────────────────────────
st.title("🧠 Sentiment Analyser")
st.caption("Powered by fine-tuned DistilBERT · Enter any text below")
st.divider()

# ─────────────────────────────────────────
# Input Section
# ─────────────────────────────────────────
st.subheader("📝 Enter your text")
user_text = st.text_area(
    label       = "Type your sentence here",
    placeholder = "e.g. I absolutely love this product!",
    height      = 120,
)

submit = st.button("🔍 Analyse Sentiment", use_container_width=True, type="primary")

# ─────────────────────────────────────────
# On Submit
# ─────────────────────────────────────────
if submit:

    if not user_text.strip():
        st.error("⚠️ Please enter some text before submitting!")

    else:
        with st.spinner("Analysing..."):
            try:
                response = requests.post(
                    API_URL,
                    json    = {"text": user_text.strip()},
                    timeout = 30
                )

                if response.status_code == 201:
                    data      = response.json()
                    sentiment = data["sentiment"]
                    scores    = data["scores"]
                    confidence= data["confidence"]

                    # Emoji and color per label
                    emoji_map = {"positive": "😊", "negative": "😞", "neutral": "😐"}
                    color_map = {"positive": "green", "negative": "red", "neutral": "orange"}

                    emoji = emoji_map.get(sentiment, "🤔")
                    color = color_map.get(sentiment, "blue")

                    # ── Result box ──────────────────────
                    st.divider()
                    st.subheader("📊 Prediction Result")

                    # Big sentiment display
                    col1, col2 = st.columns([1, 4])
                    with col1:
                        st.markdown(f"<h1 style='font-size:64px;text-align:center'>{emoji}</h1>", unsafe_allow_html=True)
                    with col2:
                        st.metric(
                            label      = "Sentiment",
                            value      = sentiment.upper(),
                            delta      = f"{confidence}% confidence"
                        )

                    st.divider()

                    # Confidence score bars
                    st.subheader("📈 Confidence Scores")

                    sorted_scores = sorted(scores.items(), key=lambda x: -x[1])

                    for label, pct in sorted_scores:
                        col_a, col_b = st.columns([3, 1])
                        with col_a:
                            st.progress(
                                value = int(pct),
                                text  = f"**{label.capitalize()}**"
                            )
                        with col_b:
                            st.metric(label="", value=f"{pct}%")

                    st.divider()
                    st.caption(f"✅ Saved to database · Record ID: {data['id']}")

                else:
                    detail = response.json().get("detail", "Unknown error")
                    st.error(f"⚠️ {detail}")

            except requests.exceptions.ConnectionError:
                st.error("""
                ❌ Cannot connect to the API server!

                Make sure FastAPI is running in another terminal:
                ```
                uvicorn main:app --host 0.0.0.0 --port 8000
                ```
                """)

            except Exception as e:
                st.error(f"❌ Something went wrong: {str(e)}")
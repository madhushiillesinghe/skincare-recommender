"""Skin Care Recommender - web app.

Run:  streamlit run app.py
"""
from __future__ import annotations

import pandas as pd
import streamlit as st
from PIL import Image

import config
from src.questionnaire import CONCERNS, QUESTIONS, SENSITIVITY_QUESTION, score_answers
from src.recommender import (UserProfile, build_routine, load_products, recommend,
                             similar_products)

st.set_page_config(page_title="Skin Care Recommender", page_icon="🧴", layout="wide")


@st.cache_data
def get_products():
    return load_products()


def model_ready() -> bool:
    return config.MODEL_PATH.exists()


products, source = get_products()

st.title("🧴 Skin Care Recommender")
st.caption("Find your skin type from a photo or a short quiz, then get products and a routine. "
           "This is not medical advice - see a dermatologist for skin problems.")

# ---------------- Sidebar: preferences ----------------
with st.sidebar:
    st.header("Your preferences")
    concerns = st.multiselect("Skin concerns", CONCERNS)
    use_budget = st.checkbox("Set a maximum price")
    max_price = None
    if use_budget:
        top = int(max(products["price"].max(), 10))
        max_price = st.slider("Max price per product (USD)", 5, top, min(50, top))
    per_cat = st.slider("Products per step", 1, 5, 3)
    st.divider()
    st.caption(f"Product data: **{source}** ({len(products):,} products)")
    st.caption("Image model: " + ("✅ trained" if model_ready() else "❌ not trained yet"))

tab_photo, tab_quiz, tab_similar = st.tabs(
    ["📷 Upload a photo", "📝 Answer questions", "🔍 Find similar products"])

# ---------------- Photo ----------------
with tab_photo:
    if not model_ready():
        st.warning("The image model is not trained yet. Follow README steps 4 and 6 "
                   "(`python -m src.train`), then restart the app. "
                   "You can use the **Answer questions** tab now.")
    else:
        st.write("Upload a clear, front-facing photo with no makeup, in daylight, "
                 "no filter.")
        file = st.file_uploader("Face photo", type=["jpg", "jpeg", "png", "webp"])
        if file:
            from src.predict import predict_image
            img = Image.open(file)
            col1, col2 = st.columns([1, 2])
            col1.image(img, width="stretch")
            with st.spinner("Analysing..."):
                res = predict_image(img)
            with col2:
                st.subheader(f"Predicted skin type: **{res['skin_type'].title()}**")
                st.progress(res["confidence"], text=f"Confidence {res['confidence']:.0%}")
                st.bar_chart(pd.Series(res["probabilities"], name="probability"))
                if not res["face_found"]:
                    st.info("No face was found, so the whole photo was used.")
                if res["confidence"] < 0.6:
                    st.warning("The model is not sure. Answer the questions too for a "
                               "better result.")
            st.session_state["photo_result"] = res

# ---------------- Questionnaire ----------------
with tab_quiz:
    with st.form("quiz"):
        answers = {}
        for q in QUESTIONS:
            answers[q["key"]] = st.radio(q["text"], list(q["options"]), index=None)
        answers["sensitivity"] = st.radio(SENSITIVITY_QUESTION["text"],
                                          list(SENSITIVITY_QUESTION["options"]),
                                          horizontal=True, index=0)
        submitted = st.form_submit_button("Find my skin type")
    if submitted:
        if any(answers[q["key"]] is None for q in QUESTIONS):
            st.error("Please answer every question.")
        else:
            st.session_state["quiz_result"] = score_answers(answers)
    if "quiz_result" in st.session_state:
        r = st.session_state["quiz_result"]
        txt = r["skin_type"].title() + (" + sensitive" if r["is_sensitive"] else "")
        st.success(f"Your skin type from the quiz: **{txt}**")

# ---------------- Decide final skin type ----------------
photo = st.session_state.get("photo_result")
quiz = st.session_state.get("quiz_result")

st.divider()
st.header("Your recommendations")

if not photo and not quiz:
    st.info("Upload a photo or answer the questions above to see recommendations.")
else:
    # The photo model only knows dry / normal / oily, so a quiz answer of
    # "combination" wins; otherwise a confident photo result wins.
    if quiz and (not photo or quiz["skin_type"] == "combination" or photo["confidence"] < 0.6):
        suggested = quiz["skin_type"]
    else:
        suggested = photo["skin_type"]
    options = ["dry", "normal", "oily", "combination"]
    c1, c2 = st.columns(2)
    skin = c1.selectbox("Skin type used (you can change it)", options,
                        index=options.index(suggested))
    sensitive = c2.checkbox("Sensitive skin",
                            value=bool(quiz and quiz["is_sensitive"]))

    user = UserProfile(skin_type=skin, is_sensitive=sensitive,
                       concerns=tuple(concerns), max_price=max_price)

    # Routine
    routine = build_routine(user)
    r1, r2 = st.columns(2)
    r1.subheader("☀️ Morning routine")
    r1.markdown("\n".join(f"{i}. {s}" for i, s in enumerate(routine["Morning"], 1)))
    r2.subheader("🌙 Night routine")
    r2.markdown("\n".join(f"{i}. {s}" for i, s in enumerate(routine["Night"], 1)))
    for t in routine["Tips"]:
        st.caption("💡 " + t)

    # Products
    recs = recommend(products, user, per_category=per_cat)
    if not recs:
        st.warning("No products match. Try a higher budget or fewer filters.")
    for step, table in recs.items():
        st.subheader(step)
        for _, p in table.iterrows():
            with st.container(border=True):
                a, b = st.columns([4, 1])
                a.markdown(f"**{p['name']}** · {p['brand']}")
                b.markdown(f"${p['price']:.0f} · ⭐ {p['rank']:.1f}")
                if p["why"]:
                    a.caption("✅ " + p["why"])
                if p["watch_out"]:
                    a.caption("⚠️ May not suit you: " + p["watch_out"])
                with a.expander("Ingredients"):
                    st.write(p["ingredients"])

# ---------------- Similar products ----------------
with tab_similar:
    st.write("Pick a product you like to find others with similar ingredients "
             "(often cheaper alternatives).")
    names = sorted(products["name"].unique())
    choice = st.selectbox("Product", names, index=None)
    if choice:
        st.dataframe(similar_products(products, choice), hide_index=True,
                     width="stretch")

"""
App Review Sentiment Analyser: Streamlit app
The app loads the trained scikit-learn pipeline (TF-IDF + Logistic Regression)
from models/sentiment_model.joblib, produced by notebooks/train_models.ipynb.

Features
--------
1. Analyse a review  - type any review, get Positive / Negative / Mixed, the
                       confidence, and the words that drove the decision.
2. Analyse an app    - give a Google Play app link or package name; the app
                       downloads its latest reviews live and summarises the
                       sentiment, compared with the real star ratings.
3. Batch analysis    - upload a CSV of reviews, get predictions for every row
                       and download the results.
4. About the model   - data, training and test results.
"""

from __future__ import annotations

import html
import json
import re
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import sklearn
import streamlit as st

# Configuration

APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "models" / "sentiment_model.joblib"
METADATA_PATH = APP_DIR / "models" / "metadata.json"

NEGATIVE_BELOW = 0.40
POSITIVE_ABOVE = 0.60

MIN_WORDS = 2           
MAX_CHARS = 5000         
MAX_BATCH_ROWS = 50_000  
COLORS = {"Positive": "#2e86ab", "Negative": "#d1495b", "Mixed": "#e0a100"}
EMOJI = {"Positive": "😊", "Negative": "😠", "Mixed": "😐"}

EXAMPLES = {
    "— choose an example —": "",
    "Clearly positive": "Love this app! It's fast, easy to use and the new design looks great.",
    "Clearly negative": "Worst update ever. The app keeps crashing and customer support is useless.",
    "Negation": "Not bad at all, I actually like it.",
    "Mixed opinion": "Great features but way too many ads, and it drains my battery.",
    "Complaint about ads": "Too many ads, uninstalling.",
}

_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_EMAIL_RE = re.compile(r"\S+@\S+\.\S+")
_REPEAT_RE = re.compile(r"(.)\1{2,}")
_KEEP_RE = re.compile(r"[^a-z0-9'!? ]+")
_PUNCT_RE = re.compile(r"([!?])")
_SPACE_RE = re.compile(r"\s+")
_WORD_RE = re.compile(r"[a-z0-9']+")
_PACKAGE_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]*(\.[A-Za-z0-9_]+)+$")


def clean_text(text: str) -> str:
    """Lower-case, remove URLs/e-mails, squeeze repeats, keep letters/digits/'!?."""
    if not isinstance(text, str):
        return ""
    t = text.lower().replace("’", "'")
    t = _URL_RE.sub(" ", t)
    t = _EMAIL_RE.sub(" ", t)
    t = _REPEAT_RE.sub(r"\1\1", t)
    t = _KEEP_RE.sub(" ", t)
    t = _PUNCT_RE.sub(r" \1 ", t)
    return _SPACE_RE.sub(" ", t).strip()


def count_words(cleaned: str) -> int:
    return len(_WORD_RE.findall(cleaned))

# Model loading, prediction and explanation

@st.cache_resource(show_spinner="Loading model...")
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_metadata() -> dict:
    return json.loads(METADATA_PATH.read_text()) if METADATA_PATH.exists() else {}


def verdict_from_prob(p: float) -> str:
    if p >= POSITIVE_ABOVE:
        return "Positive"
    if p <= NEGATIVE_BELOW:
        return "Negative"
    return "Mixed"


def predict_one(model, text: str) -> dict:
    """Clean, validate, predict and explain one review."""
    text = text.strip()
    warnings = []
    if len(text) > MAX_CHARS:
        text = text[:MAX_CHARS]
        warnings.append(f"The review was longer than {MAX_CHARS:,} characters and was truncated.")

    cleaned = clean_text(text)
    tfidf, clf = model.named_steps["tfidf"], model.named_steps["clf"]
    x = tfidf.transform([cleaned])

    if count_words(cleaned) < MIN_WORDS:
        warnings.append("Very short review: one-word reviews give less reliable predictions.")
    if x.nnz == 0:
        warnings.append("None of these words were seen during training (non-English text or gibberish?). "
                        "The result reflects only the model's default bias, not the review.")

    p = float(clf.predict_proba(x)[0, 1])

    # Contribution of each n-gram = tf-idf value x Logistic Regression weight.
    names = tfidf.get_feature_names_out()[x.indices]
    contrib = x.data * clf.coef_[0][x.indices]
    contributions = sorted(zip(names, contrib), key=lambda t: -abs(t[1]))

    return {"text": text, "cleaned": cleaned, "prob_positive": p, "verdict": verdict_from_prob(p),
            "contributions": contributions, "warnings": warnings}


def predict_many(model, texts: pd.Series) -> pd.DataFrame:
    """Vectorised prediction for many reviews."""
    cleaned = texts.fillna("").astype(str).str.slice(0, MAX_CHARS).map(clean_text)
    p = model.predict_proba(cleaned)[:, 1]
    return pd.DataFrame({"prob_positive": p.round(4),
                         "sentiment": [verdict_from_prob(v) for v in p]}, index=texts.index)


def highlight_words(model, text: str) -> str:
    """HTML of the original review with each word coloured by its model weight."""
    vocab = model.named_steps["tfidf"].vocabulary_
    coef = model.named_steps["clf"].coef_[0]
    max_w = np.abs(coef).max()
    spans = []
    for word in text.split():
        w = sum(coef[vocab[t]] for t in clean_text(word).split() if t in vocab)
        alpha = min(abs(w) / max_w * 2.5, 0.85)
        if alpha < 0.08:
            spans.append(html.escape(word))
            continue
        rgb = "46,134,171" if w > 0 else "209,73,91"
        spans.append(f'<span style="background:rgba({rgb},{alpha:.2f});border-radius:4px;'
                     f'padding:1px 3px" title="weight {w:+.2f}">{html.escape(word)}</span>')
    return " ".join(spans)


def parse_app_id(value: str) -> str | None:
    """Accept a Play Store URL or package name; return the package name or None."""
    value = (value or "").strip()
    m = re.search(r"[?&]id=([A-Za-z0-9_.]+)", value)
    if m:
        value = m.group(1)
    return value if _PACKAGE_RE.match(value) else None


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_play_reviews(app_id: str, n: int, country: str) -> tuple[dict, pd.DataFrame]:
    """Download app info and the n newest English reviews from Google Play."""
    from google_play_scraper import Sort, app, reviews

    info = app(app_id, lang="en", country=country)
    rows, token = [], None
    while len(rows) < n:
        count = min(200, n - len(rows))
        if token is None:
            page, token = reviews(app_id, lang="en", country=country, sort=Sort.NEWEST, count=count)
        else:
            page, token = reviews(app_id, continuation_token=token)
        if not page:
            break
        rows += [{"date": r["at"], "stars": r["score"], "review": r["content"]} for r in page]
        if token is None or getattr(token, "token", None) is None:
            break
    meta = {"title": info.get("title"), "developer": info.get("developer"), "icon": info.get("icon"),
            "score": info.get("score"), "ratings": info.get("ratings"), "genre": info.get("genre")}
    return meta, pd.DataFrame(rows[:n])


def _color_scale():
    return alt.Scale(domain=list(COLORS), range=list(COLORS.values()))


def sentiment_bar_chart(counts: pd.Series):
    """Horizontal bar chart of how many reviews fall in each sentiment class."""
    df = pd.DataFrame({"sentiment": counts.index, "reviews": counts.values})
    chart = alt.Chart(df).mark_bar().encode(
        x=alt.X("reviews:Q", title="Reviews"),
        y=alt.Y("sentiment:N", sort=["Negative", "Mixed", "Positive"], title=None),
        color=alt.Color("sentiment:N", scale=_color_scale(), legend=None),
        tooltip=["sentiment", "reviews"],
    ).properties(height=140)
    st.altair_chart(chart)


def contribution_chart(contributions: list[tuple[str, float]]):
    """Bar chart of the n-grams that influenced one prediction the most."""
    df = pd.DataFrame(contributions[:10], columns=["phrase", "contribution"])
    df["direction"] = np.where(df["contribution"] > 0, "Positive", "Negative")
    chart = alt.Chart(df).mark_bar().encode(
        x=alt.X("contribution:Q", title="Contribution (← Negative | Positive →)"),
        y=alt.Y("phrase:N", sort="-x", title=None),
        color=alt.Color("direction:N", scale=_color_scale(), legend=None),
        tooltip=["phrase", alt.Tooltip("contribution:Q", format="+.3f")],
    ).properties(height=30 * len(df) + 40)
    st.altair_chart(chart)

# Page setup

st.set_page_config(page_title="App Review Sentiment Analyser", page_icon="💬", layout="wide")

if not MODEL_PATH.exists():
    st.error(f"Model file not found: `{MODEL_PATH.relative_to(APP_DIR)}`. "
             "Train the model with notebooks/train_models.ipynb and copy the `model` "
             "folder's files into `models/`.")
    st.stop()

model = load_model()
meta = load_metadata()

with st.sidebar:
    st.header("💬 About")
    st.write("Classifies app reviews as **Positive**, **Negative** or **Mixed** "
             "using a model trained on 58,000+ Google Play reviews from 46 apps.")
    if meta:
        m = meta.get("test_metrics", {})
        c1, c2 = st.columns(2)
        c1.metric("Test accuracy", f"{m.get('accuracy', 0):.1%}")
        c2.metric("Macro-F1", f"{m.get('f1_macro', 0):.3f}")
        st.caption(f"Model: {meta.get('model')} · TF-IDF n-grams {meta['hyperparameters']['ngram_range']}")
        if meta.get("sklearn_version") and meta["sklearn_version"] != sklearn.__version__:
            st.warning(f"Model trained with scikit-learn {meta['sklearn_version']} but running "
                       f"{sklearn.__version__}. Predictions may be affected.")
    st.divider()
    st.caption(f"**Mixed** = model probability between {NEGATIVE_BELOW:.0%} and {POSITIVE_ABOVE:.0%}: "
               "the review contains both praise and complaints, or too little evidence.")

st.title("App Review Sentiment Analyser")
st.write("Find out instantly whether app reviews are positive or negative, for one review, "
         "a whole app on Google Play, or a CSV file.")

tab_single, tab_app, tab_batch, tab_about = st.tabs(
    ["✍️ Analyse a review", "📱 Analyse an app", "📄 Batch (CSV)", "ℹ️ About the model"])

# Tab 1: single review

with tab_single:
    example = st.selectbox("Try an example", list(EXAMPLES), key="example")
    if example != "— choose an example —":
        st.session_state["review_text"] = EXAMPLES[example]
    text = st.text_area("Review", key="review_text", height=130, max_chars=MAX_CHARS,
                        placeholder="e.g. The app is great but crashes after the last update...")

    if st.button("Analyse", type="primary", key="analyse_btn"):
        if not text.strip():
            st.warning("Please type or paste a review first.")
        else:
            res = predict_one(model, text)
            for w in res["warnings"]:
                st.warning(w)

            v, p = res["verdict"], res["prob_positive"]
            conf = max(p, 1 - p)
            c1, c2, c3 = st.columns([1.3, 1, 1])
            c1.markdown(f"<h2 style='color:{COLORS[v]};margin:0'>{EMOJI[v]} {v}</h2>",
                        unsafe_allow_html=True)
            c2.metric("Probability positive", f"{p:.1%}")
            c3.metric("Confidence", f"{conf:.1%}")
            st.progress(p, text="Negative ◀────────▶ Positive")

            st.subheader("Why?")
            st.caption("Words coloured **blue** push towards Positive, **red** towards Negative. "
                       "Stronger colour = stronger influence.")
            st.markdown(f"<div style='font-size:1.1rem;line-height:2'>{highlight_words(model, res['text'])}</div>",
                        unsafe_allow_html=True)

            if res["contributions"]:
                contribution_chart(res["contributions"])

            with st.expander("Text as seen by the model"):
                st.code(res["cleaned"] or "(empty after cleaning)")

# Tab 2: live analysis of a Google Play app

with tab_app:
    st.write("Paste a Google Play link (or package name). The newest reviews are downloaded "
             "live and analysed by the model.")
    c1, c2, c3 = st.columns([3, 1, 1])
    app_input = c1.text_input("Google Play link or package name", key="app_input",
                              placeholder="https://play.google.com/store/apps/details?id=com.spotify.music")
    n_reviews = c2.number_input("Reviews", min_value=50, max_value=1000, value=200, step=50, key="n_reviews")
    country = c3.selectbox("Store country", ["gb", "us", "in", "au", "ca"], key="country")

    if st.button("Fetch and analyse", type="primary", key="fetch_btn"):
        app_id = parse_app_id(app_input)
        if app_id is None:
            st.error("That does not look like a Google Play link or package name "
                     "(example: `com.spotify.music`).")
        else:
            try:
                with st.spinner(f"Downloading {n_reviews} reviews of {app_id}..."):
                    info, df = fetch_play_reviews(app_id, int(n_reviews), country)
            except Exception as e:  # app not found, no internet, Play Store change
                name = type(e).__name__
                if name == "NotFoundError":
                    st.error(f"App `{app_id}` was not found on Google Play ({country.upper()} store).")
                else:
                    st.error(f"Could not download reviews ({name}). Check your internet connection and try again.")
                df = None

            if df is not None and df.empty:
                st.info("This app has no English reviews in this store.")
            elif df is not None:
                df = df.join(predict_many(model, df["review"]))

                h1, h2 = st.columns([1, 8])
                if info.get("icon"):
                    h1.image(info["icon"], width=72)
                h2.subheader(info.get("title") or app_id)
                h2.caption(f"{info.get('developer')} · {info.get('genre')} · "
                           f"store rating {info.get('score') or 0:.2f} ★")

                share_pos = (df["sentiment"] == "Positive").mean()
                share_neg = (df["sentiment"] == "Negative").mean()
                k1, k2, k3, k4 = st.columns(4)
                k1.metric("Reviews analysed", len(df))
                k2.metric("Positive", f"{share_pos:.0%}")
                k3.metric("Negative", f"{share_neg:.0%}")
                k4.metric("Average stars (these reviews)", f"{df['stars'].mean():.2f} ★")

                sentiment_bar_chart(df["sentiment"].value_counts())

                # How often does the model agree with the stars the users gave?
                rated = df[df["stars"] != 3]
                if len(rated):
                    truth = np.where(rated["stars"] >= 4, "Positive", "Negative")
                    decided = rated["sentiment"] != "Mixed"
                    agree = (rated.loc[decided, "sentiment"] == truth[decided.values]).mean()
                    st.caption(f"Agreement with users' own star ratings (excluding 3★ and Mixed): "
                               f"**{agree:.0%}** of {int(decided.sum())} reviews.")

                left, right = st.columns(2)
                with left:
                    st.markdown("**Most negative reviews**")
                    for _, r in df.nsmallest(5, "prob_positive").iterrows():
                        st.error(f"{'★' * int(r['stars'])} {r['review'][:300]}")
                with right:
                    st.markdown("**Most positive reviews**")
                    for _, r in df.nlargest(5, "prob_positive").iterrows():
                        st.success(f"{'★' * int(r['stars'])} {r['review'][:300]}")

                with st.expander("All reviews"):
                    st.dataframe(df, hide_index=True)
                st.download_button("Download results (CSV)", df.to_csv(index=False).encode(),
                                   file_name=f"{app_id}_sentiment.csv", mime="text/csv", key="dl_app")

# Tab 3: batch CSV

with tab_batch:
    st.write(f"Upload a CSV file with one review per row (up to {MAX_BATCH_ROWS:,} rows). "
             "Every row gets a sentiment and a probability.")
    upload = st.file_uploader("CSV file", type=["csv"], key="csv_upload")
    if upload is not None:
        try:
            data = pd.read_csv(upload)
        except Exception:
            data = None
            st.error("Could not read the file. Please upload a valid comma-separated CSV file.")

        if data is not None:
            text_cols = [c for c in data.columns if data[c].dtype == object]
            if data.empty or not text_cols:
                st.error("The file has no rows or no text column.")
            else:
                if len(data) > MAX_BATCH_ROWS:
                    st.warning(f"Only the first {MAX_BATCH_ROWS:,} rows are analysed.")
                    data = data.head(MAX_BATCH_ROWS)
                guess = next((c for c in text_cols if c.lower() in ("review", "text", "content", "comment")),
                             text_cols[0])
                col = st.selectbox("Column containing the review text", text_cols,
                                   index=text_cols.index(guess), key="text_col")
                result = data.join(predict_many(model, data[col]))

                counts = result["sentiment"].value_counts()
                k1, k2, k3 = st.columns(3)
                k1.metric("Rows", f"{len(result):,}")
                k2.metric("Positive", f"{counts.get('Positive', 0) / len(result):.0%}")
                k3.metric("Negative", f"{counts.get('Negative', 0) / len(result):.0%}")
                sentiment_bar_chart(counts)
                st.dataframe(result.head(200), hide_index=True)
                st.download_button("Download results (CSV)", result.to_csv(index=False).encode(),
                                   file_name="sentiment_results.csv", mime="text/csv", key="dl_batch")

# ---------------------------------------------------------------------------
# Tab 4: about the model
# ---------------------------------------------------------------------------

with tab_about:
    st.subheader("How the product was built")
    st.markdown("""
1. **Data collection:** our own Python scraper downloaded 138,000 English Google Play reviews
   from 46 apps in 22 categories, with equal numbers of 1, 2, 3, 4 and 5-star reviews.
2. **Labelling:** 1-2★ → Negative, 4-5★ → Positive; 3★ reviews removed as ambiguous.
3. **Cleaning:** lower-casing, URL removal, duplicate and contradictory reviews removed →
   83,208 reviews, split 70 / 15 / 15 into train / validation / test.
4. **Models compared:** TF-IDF with Naive Bayes, Logistic Regression and Linear SVM.
5. **Deployed model:** Logistic Regression. Within 0.2 points of the best macro-F1, and unlike
   the SVM it gives probabilities (the confidence shown in this app) and readable word weights
   (the colouring in *Analyse a review*).
""")
    if meta:
        st.json(meta, expanded=False)
    st.subheader("Limitations")
    st.markdown("""
- English only. Sarcasm (*"Great, another update that breaks everything"*) can fool it.
- Star ratings are noisy labels: some users give 1★ to a positive text, which limits accuracy.
- Bag-of-words model: word order beyond two-word phrases is not understood.
""")

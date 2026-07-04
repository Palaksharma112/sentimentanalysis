
import io
import re
from collections import Counter

import matplotlib.pyplot as plt
import nltk
import pandas as pd
import seaborn as sns
import streamlit as st
from nltk.sentiment.vader import SentimentIntensityAnalyzer

# ---------------------------------------------------------------
# Page setup & visual theme
# ---------------------------------------------------------------
st.set_page_config(page_title="Sentiment Analysis Dashboard", page_icon="💬", layout="wide")

PALETTE = {
    "ink": "#16302b",
    "ink_soft": "#4a5c56",
    "gold_deep": "#8f6a1f",
    "rust": "#a8452f",
    "green": "#4c7a5e",
    "white": "#fffdf8",
}
SENTIMENT_COLORS = {"positive": "#4c7a5e", "neutral": "#b3862f", "negative": "#a8452f"}

sns.set_theme(style="whitegrid", rc={
    "axes.facecolor": PALETTE["white"],
    "figure.facecolor": PALETTE["white"],
    "axes.edgecolor": "#d8d1bd",
    "grid.color": "#e7e1d1",
    "text.color": PALETTE["ink"],
    "axes.labelcolor": PALETTE["ink_soft"],
    "xtick.color": PALETTE["ink_soft"],
    "ytick.color": PALETTE["ink_soft"],
})
plt.rcParams["font.family"] = "sans-serif"

st.markdown(
    """
    <style>
    .block-container{ padding-top: 2rem; }
    div[data-testid="stMetric"]{
        background: #fffdf8; border: 1px solid #d8d1bd;
        border-radius: 6px; padding: 14px 16px;
    }
    div[data-testid="stMetricLabel"]{ color: #4a5c56; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------
# VADER setup (cached so the lexicon only loads once per session)
# ---------------------------------------------------------------
@st.cache_resource
def get_analyzer() -> SentimentIntensityAnalyzer:
    try:
        return SentimentIntensityAnalyzer()
    except LookupError:
        nltk.download("vader_lexicon")
        return SentimentIntensityAnalyzer()


analyzer = get_analyzer()

POS_THRESHOLD = 0.05
NEG_THRESHOLD = -0.05


def classify(text: str) -> dict:
    """Return sentiment label + the four VADER scores for one piece of text."""
    scores = analyzer.polarity_scores(str(text))
    compound = scores["compound"]
    if compound >= POS_THRESHOLD:
        label = "positive"
    elif compound <= NEG_THRESHOLD:
        label = "negative"
    else:
        label = "neutral"
    return {"label": label, **scores}


STOPWORDS = set("""
a an the this that these those is are was were be been being to of in on for and or but
with as at by from it its it's i you he she we they my your his her our their not no
do does did doing have has had having will would can could should just very so than then
if it's i'm i've i'll
""".split())


def top_words(texts: pd.Series, n: int = 12) -> pd.Series:
    words = []
    for t in texts:
        for w in re.findall(r"[a-zA-Z']+", str(t).lower()):
            if w not in STOPWORDS and len(w) > 2:
                words.append(w)
    return pd.Series(Counter(words)).sort_values(ascending=False).head(n)


# ---------------------------------------------------------------
# Sidebar — mode + data source
# ---------------------------------------------------------------
with st.sidebar:
    st.title("💬 Sentiment controls")
    mode = st.radio("Mode", ["Single text", "Batch analysis"])

st.title("Sentiment Analysis Dashboard")
st.caption("Classify reviews, social posts, or news snippets as positive, negative, or neutral — powered by VADER, running fully offline.")

# =================================================================
# MODE 1 — Single text
# =================================================================
if mode == "Single text":
    example = "The new update is fantastic, everything runs so much smoother now!"
    text_input = st.text_area("Paste a review, post, or headline", value="", placeholder=example, height=140)

    if st.button("Analyze sentiment", type="primary") or text_input:
        if text_input.strip():
            result = classify(text_input)
            label = result["label"]

            c1, c2 = st.columns([1, 2])
            with c1:
                st.markdown(f"### {label.capitalize()}")
                st.metric("Compound score", f"{result['compound']:+.3f}", help="Ranges from -1 (most negative) to +1 (most positive)")

            with c2:
                fig, ax = plt.subplots(figsize=(6, 1.6))
                cats = ["negative", "neutral", "positive"]
                vals = [result["neg"], result["neu"], result["pos"]]
                colors = [SENTIMENT_COLORS[c] for c in cats]
                ax.barh(["mix"], [vals[0]], color=colors[0], label="negative")
                ax.barh(["mix"], [vals[1]], left=vals[0], color=colors[1], label="neutral")
                ax.barh(["mix"], [vals[2]], left=vals[0] + vals[1], color=colors[2], label="positive")
                ax.set_xlim(0, 1)
                ax.set_yticks([])
                ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.8), ncol=3, frameon=False)
                sns.despine(fig, left=True)
                st.pyplot(fig, width="stretch")

            st.caption(
                f"neg: {result['neg']:.2f} · neu: {result['neu']:.2f} · pos: {result['pos']:.2f}"
            )
        else:
            st.info("Type or paste some text above, then click **Analyze sentiment**.")

# =================================================================
# MODE 2 — Batch analysis
# =================================================================
else:
    st.subheader("Upload text data")
    uploaded = st.file_uploader("CSV with a text column (reviews, tweets, headlines...)", type=["csv"])

    if uploaded is not None:
        raw = pd.read_csv(io.BytesIO(uploaded.getvalue()))
        st.success(f"Loaded {len(raw):,} rows from **{uploaded.name}**.")
    else:
        raw = pd.read_csv("sample_reviews.csv")
        st.info("Using built-in sample data: 260 synthetic reviews, tweets, and news snippets.")

    cols = raw.columns.tolist()
    text_col = st.selectbox(
        "Which column holds the text?",
        cols,
        index=cols.index("text") if "text" in cols else 0,
    )
    date_col = st.selectbox(
        "Date column (optional, enables trend chart)",
        ["(none)"] + cols,
        index=(cols.index("date") + 1) if "date" in cols else 0,
    )
    source_col = st.selectbox(
        "Source/category column (optional, e.g. Twitter / Review / News)",
        ["(none)"] + cols,
        index=(cols.index("source") + 1) if "source" in cols else 0,
    )

    if st.button("Run sentiment analysis", type="primary"):
        df = raw.copy()
        df = df[df[text_col].notna()].reset_index(drop=True)

        with st.spinner(f"Scoring {len(df):,} rows with VADER…"):
            results = df[text_col].apply(classify).apply(pd.Series)
        df = pd.concat([df, results], axis=1)

        if date_col != "(none)":
            df["_date"] = pd.to_datetime(df[date_col], errors="coerce")

        st.session_state["scored_df"] = df
        st.session_state["text_col"] = text_col
        st.session_state["date_col"] = date_col
        st.session_state["source_col"] = source_col

    if "scored_df" in st.session_state:
        df = st.session_state["scored_df"]
        text_col = st.session_state["text_col"]
        date_col = st.session_state["date_col"]
        source_col = st.session_state["source_col"]

        st.divider()

        # ---- KPIs ----
        counts = df["label"].value_counts()
        total = len(df)
        pos_pct = counts.get("positive", 0) / total * 100
        neu_pct = counts.get("neutral", 0) / total * 100
        neg_pct = counts.get("negative", 0) / total * 100
        avg_compound = df["compound"].mean()

        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Texts analyzed", f"{total:,}")
        k2.metric("Positive", f"{pos_pct:.0f}%")
        k3.metric("Neutral", f"{neu_pct:.0f}%")
        k4.metric("Negative", f"{neg_pct:.0f}%")
        k5.metric("Avg. sentiment", f"{avg_compound:+.2f}")

        # ---- Narrative ----
        leading = counts.idxmax()
        story = f"**{leading.capitalize()}** sentiment dominates, at **{counts.max() / total * 100:.0f}%** of all texts."
        if date_col != "(none)" and df["_date"].notna().any():
            by_time = df.dropna(subset=["_date"]).set_index("_date").resample("W")["compound"].mean()
            if len(by_time) >= 2:
                trend = "improving" if by_time.iloc[-1] > by_time.iloc[0] else "declining"
                story += f" Public opinion appears to be **{trend}** over the period covered."
        if source_col != "(none)":
            by_source = df.groupby(source_col)["compound"].mean().sort_values(ascending=False)
            if len(by_source):
                story += f" **{by_source.index[0]}** shows the most positive tone overall."
        st.info(story, icon="💡")

        tab_dist, tab_trend, tab_words, tab_examples, tab_data = st.tabs(
            ["📊 Distribution", "📈 Trend", "🔤 Top words", "📝 Examples", "🗂 Data"]
        )

        with tab_dist:
            c1, c2 = st.columns(2)
            with c1:
                fig, ax = plt.subplots(figsize=(5, 4))
                order = ["positive", "neutral", "negative"]
                vals = [counts.get(o, 0) for o in order]
                ax.bar(order, vals, color=[SENTIMENT_COLORS[o] for o in order])
                ax.set_title("Sentiment counts", fontsize=13, color=PALETTE["ink"], loc="left", pad=12)
                ax.set_ylabel("Texts")
                sns.despine(fig)
                st.pyplot(fig, width="stretch")
            with c2:
                fig2, ax2 = plt.subplots(figsize=(5, 4))
                ax2.pie(
                    vals, labels=order, colors=[SENTIMENT_COLORS[o] for o in order],
                    autopct="%1.0f%%", startangle=90,
                    wedgeprops={"edgecolor": PALETTE["white"], "linewidth": 2},
                )
                ax2.set_title("Sentiment share", fontsize=13, color=PALETTE["ink"], loc="left", pad=12)
                st.pyplot(fig2, width="stretch")

            if source_col != "(none)":
                fig3, ax3 = plt.subplots(figsize=(10, 4))
                cross = pd.crosstab(df[source_col], df["label"], normalize="index")[
                    [c for c in ["positive", "neutral", "negative"] if c in df["label"].unique()]
                ]
                cross.plot(kind="bar", stacked=True, ax=ax3,
                           color=[SENTIMENT_COLORS[c] for c in cross.columns])
                ax3.set_title(f"Sentiment mix by {source_col}", fontsize=13, color=PALETTE["ink"], loc="left", pad=12)
                ax3.set_ylabel("Share of texts")
                ax3.set_xlabel("")
                ax3.tick_params(axis="x", rotation=0)
                ax3.legend(title="", frameon=False, loc="upper right")
                sns.despine(fig3)
                st.pyplot(fig3, width="stretch")

        with tab_trend:
            if date_col != "(none)" and df["_date"].notna().any():
                by_time_counts = df.dropna(subset=["_date"]).groupby(
                    [pd.Grouper(key="_date", freq="W"), "label"]
                ).size().unstack(fill_value=0)
                by_time_counts = by_time_counts[
                    [c for c in ["positive", "neutral", "negative"] if c in by_time_counts.columns]
                ]

                fig4, ax4 = plt.subplots(figsize=(10, 4))
                for label in by_time_counts.columns:
                    ax4.plot(by_time_counts.index, by_time_counts[label], marker="o",
                             color=SENTIMENT_COLORS[label], label=label)
                ax4.set_title("Weekly sentiment volume", fontsize=13, color=PALETTE["ink"], loc="left", pad=12)
                ax4.set_ylabel("Texts")
                ax4.legend(frameon=False)
                fig4.autofmt_xdate()
                sns.despine(fig4)
                st.pyplot(fig4, width="stretch")

                by_time_avg = df.dropna(subset=["_date"]).set_index("_date").resample("W")["compound"].mean()
                fig5, ax5 = plt.subplots(figsize=(10, 3.2))
                ax5.plot(by_time_avg.index, by_time_avg.values, marker="o", color=PALETTE["gold_deep"])
                ax5.axhline(0, color="#d8d1bd", linewidth=1)
                ax5.set_title("Average weekly sentiment score", fontsize=13, color=PALETTE["ink"], loc="left", pad=12)
                ax5.set_ylabel("Compound score")
                fig5.autofmt_xdate()
                sns.despine(fig5)
                st.pyplot(fig5, width="stretch")
            else:
                st.write("No usable date column selected — pick one in the setup above to see trends over time.")

        with tab_words:
            c3, c4 = st.columns(2)
            with c3:
                pos_words = top_words(df.loc[df["label"] == "positive", text_col])
                if len(pos_words):
                    fig6, ax6 = plt.subplots(figsize=(5.2, 4.5))
                    ax6.barh(pos_words.index[::-1], pos_words.values[::-1], color=SENTIMENT_COLORS["positive"])
                    ax6.set_title("Most common words — positive", fontsize=13, color=PALETTE["ink"], loc="left", pad=12)
                    sns.despine(fig6)
                    st.pyplot(fig6, width="stretch")
            with c4:
                neg_words = top_words(df.loc[df["label"] == "negative", text_col])
                if len(neg_words):
                    fig7, ax7 = plt.subplots(figsize=(5.2, 4.5))
                    ax7.barh(neg_words.index[::-1], neg_words.values[::-1], color=SENTIMENT_COLORS["negative"])
                    ax7.set_title("Most common words — negative", fontsize=13, color=PALETTE["ink"], loc="left", pad=12)
                    sns.despine(fig7)
                    st.pyplot(fig7, width="stretch")

        with tab_examples:
            c5, c6 = st.columns(2)
            with c5:
                st.markdown("**Most positive**")
                top_pos = df.sort_values("compound", ascending=False).head(5)
                for _, row in top_pos.iterrows():
                    st.markdown(f"> {row[text_col]}  \n*compound: {row['compound']:+.2f}*")
            with c6:
                st.markdown("**Most negative**")
                top_neg = df.sort_values("compound", ascending=True).head(5)
                for _, row in top_neg.iterrows():
                    st.markdown(f"> {row[text_col]}  \n*compound: {row['compound']:+.2f}*")

        with tab_data:
            display_cols = [c for c in df.columns if c != "_date"]
            st.dataframe(df[display_cols], width="stretch", height=420)
            csv_bytes = df[display_cols].to_csv(index=False).encode("utf-8")
            st.download_button(
                "Download scored data as CSV",
                data=csv_bytes,
                file_name="sentiment_results.csv",
                mime="text/csv",
            )
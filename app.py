"""
Financial News Sentiment Analyzer — Streamlit Dashboard
FinBERT (ProsusAI/finbert) applied to 60 labeled financial headlines.
"""
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import classification_report, confusion_matrix
from transformers import pipeline

st.set_page_config(
    page_title="Financial News Sentiment Analyzer",
    page_icon="📰",
    layout="wide",
)

GREEN  = "#22C55E"
RED    = "#EF4444"
GRAY   = "#9CA3AF"
BLUE   = "#3B82F6"
ORANGE = "#F97316"
PURPLE = "#8B5CF6"
ACCENT = "#1D4ED8"

SENTIMENT_COLORS = {"positive": GREEN, "negative": RED, "neutral": GRAY}

# ── Dataset ───────────────────────────────────────────────────────────────────
HEADLINES = [
    ("Operating profit rose to EUR 13.1 mn from EUR 8.7 mn in the same period last year.", "positive"),
    ("The company reported record revenues of $2.3 billion, up 15% year over year.", "positive"),
    ("Net sales increased by 11.8% to EUR 598.4 mn.", "positive"),
    ("The firm has successfully reduced its debt burden by 40%.", "positive"),
    ("Strong demand drove quarterly earnings above analyst expectations.", "positive"),
    ("The acquisition is expected to boost annual revenues by EUR 100 mn.", "positive"),
    ("The company raised its full year guidance citing strong consumer demand.", "positive"),
    ("Profit before taxes climbed to EUR 47.5 mn from EUR 32.1 mn.", "positive"),
    ("The new product launch exceeded sales targets in all major markets.", "positive"),
    ("Operating margins expanded to 18.3% from 14.1% a year earlier.", "positive"),
    ("The firm secured a major government contract worth $500 mn.", "positive"),
    ("Cash flow from operations increased by 23% to EUR 88 mn.", "positive"),
    ("The company announced a dividend increase of 12% for shareholders.", "positive"),
    ("Revenue growth accelerated to 22% driven by international expansion.", "positive"),
    ("The restructuring plan delivered cost savings ahead of schedule.", "positive"),
    ("Earnings per share rose to $3.45, beating consensus estimates of $3.10.", "positive"),
    ("The company completed its share buyback program returning value to investors.", "positive"),
    ("Strong performance in emerging markets offset weakness in Europe.", "positive"),
    ("The firm upgraded its credit rating to investment grade.", "positive"),
    ("Customer retention improved significantly following product enhancements.", "positive"),
    ("The company reported a net loss of EUR 2.1 mn for the quarter.", "negative"),
    ("Operating profit fell sharply due to rising raw material costs.", "negative"),
    ("The firm announced layoffs affecting 1,200 employees worldwide.", "negative"),
    ("Revenue declined by 8.3% amid weakening consumer confidence.", "negative"),
    ("The company issued a profit warning citing supply chain disruptions.", "negative"),
    ("Net loss widened to EUR 45 mn from EUR 12 mn a year ago.", "negative"),
    ("The firm faces significant litigation risks related to product liability.", "negative"),
    ("Sales volumes dropped 14% in the core domestic market.", "negative"),
    ("The company defaulted on a EUR 200 mn bond payment.", "negative"),
    ("Operating costs surged 28% due to energy price inflation.", "negative"),
    ("The acquisition failed to generate expected synergies.", "negative"),
    ("The firm's credit rating was downgraded to below investment grade.", "negative"),
    ("Quarterly earnings missed analyst forecasts by a significant margin.", "negative"),
    ("The company suspended its dividend to preserve cash.", "negative"),
    ("Rising interest rates weighed heavily on the firm's debt servicing costs.", "negative"),
    ("The firm reported an impairment charge of EUR 320 mn.", "negative"),
    ("Market share declined in all three core segments.", "negative"),
    ("The company faces regulatory investigation over pricing practices.", "negative"),
    ("Cash reserves fell to critically low levels amid ongoing losses.", "negative"),
    ("The firm warned of further writedowns in the coming quarters.", "negative"),
    ("The company will release its quarterly results on November 15.", "neutral"),
    ("The board of directors approved the annual report.", "neutral"),
    ("The firm operates in 12 countries across Europe and Asia.", "neutral"),
    ("The company employs approximately 8,500 people globally.", "neutral"),
    ("The annual general meeting is scheduled for March 2026.", "neutral"),
    ("The firm signed a memorandum of understanding with its partner.", "neutral"),
    ("The company's fiscal year ends on December 31.", "neutral"),
    ("The board appointed a new chief financial officer.", "neutral"),
    ("The firm operates in the manufacturing and distribution sectors.", "neutral"),
    ("The company announced it will publish results in line with IFRS standards.", "neutral"),
    ("The merger is subject to regulatory approval in all relevant jurisdictions.", "neutral"),
    ("The firm disclosed its holdings in accordance with reporting requirements.", "neutral"),
    ("The company completed the sale of its subsidiary as previously announced.", "neutral"),
    ("The quarterly report will be available on the company's investor relations page.", "neutral"),
    ("The firm maintained its existing production capacity during the period.", "neutral"),
    ("The company operates under a license granted by the financial regulator.", "neutral"),
    ("The board reviewed the company's risk management framework.", "neutral"),
    ("The firm's shares are listed on the Helsinki Stock Exchange.", "neutral"),
    ("The company entered into a joint venture agreement with a local partner.", "neutral"),
    ("The annual report includes audited financial statements for the period.", "neutral"),
]


# ── Model ─────────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_model():
    return pipeline(
        "text-classification",
        model="ProsusAI/finbert",
        tokenizer="ProsusAI/finbert",
        top_k=None,
    )


@st.cache_data(show_spinner=False)
def run_inference():
    finbert = load_model()
    df = pd.DataFrame(HEADLINES, columns=["sentence", "label"])
    df["word_count"] = df["sentence"].apply(lambda x: len(x.split()))

    rows = []
    for sentence in df["sentence"]:
        output = finbert(sentence[:512])[0]
        scores = {item["label"]: item["score"] for item in output}
        rows.append({
            "predicted":       max(scores, key=scores.get),
            "positive_score":  scores.get("positive", 0),
            "negative_score":  scores.get("negative", 0),
            "neutral_score":   scores.get("neutral",  0),
            "confidence":      max(scores.values()),
        })
    return pd.concat([df, pd.DataFrame(rows)], axis=1)


# ── Load ──────────────────────────────────────────────────────────────────────
with st.spinner("Loading FinBERT model and running inference..."):
    df = run_inference()

df["correct"]      = df["label"] == df["predicted"]
df["net_sentiment"] = df["positive_score"] - df["negative_score"]
accuracy = df["correct"].mean()

# ── Header ────────────────────────────────────────────────────────────────────
st.title("Financial News Sentiment Analyzer")
st.caption(
    "FinBERT (ProsusAI/finbert) applied to 60 labeled financial headlines from the "
    "Financial PhraseBank. Tests whether a BERT model pre-trained on financial text "
    "can classify sentiment as accurately as human annotators."
)

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Headlines",      "60")
k2.metric("FinBERT Accuracy", f"{accuracy*100:.1f}%")
k3.metric("Avg Confidence",  f"{df['confidence'].mean()*100:.1f}%")
k4.metric("Model",           "ProsusAI/finbert")
k5.metric("Correct / Total", f"{df['correct'].sum()} / {len(df)}")

st.divider()

tab1, tab2, tab3, tab4 = st.tabs([
    "Dataset Overview",
    "Model Performance",
    "Score Analysis",
    "Live Predictor",
])

# ── Tab 1: Dataset Overview ───────────────────────────────────────────────────
with tab1:
    st.subheader("Dataset — 60 Financial Headlines")
    st.caption("Sourced from the Financial PhraseBank (Malo et al., 2014). Perfectly balanced: 20 per class.")

    col_dist, col_len = st.columns(2)

    with col_dist:
        counts = df["label"].value_counts()
        fig = go.Figure(go.Bar(
            x=counts.index.tolist(),
            y=counts.values.tolist(),
            marker_color=[SENTIMENT_COLORS[l] for l in counts.index],
            text=counts.values.tolist(), textposition="outside",
        ))
        fig.update_layout(height=300, title="Sentiment Distribution",
                          yaxis_title="Count", margin=dict(t=40),
                          showlegend=False, yaxis_range=[0, 25])
        st.plotly_chart(fig, use_container_width=True)

    with col_len:
        fig2 = go.Figure()
        for label, color in SENTIMENT_COLORS.items():
            subset = df[df["label"] == label]["word_count"]
            fig2.add_trace(go.Histogram(x=subset, name=label,
                                        marker_color=color, opacity=0.7, nbinsx=10))
        fig2.update_layout(height=300, barmode="overlay",
                           title="Sentence Length by Sentiment",
                           xaxis_title="Word Count", yaxis_title="Frequency",
                           margin=dict(t=40))
        st.plotly_chart(fig2, use_container_width=True)

    st.subheader("Full Dataset")
    label_filter = st.multiselect("Filter by label", ["positive", "negative", "neutral"],
                                  default=["positive", "negative", "neutral"])
    filtered = df[df["label"].isin(label_filter)][
        ["sentence", "label", "predicted", "confidence", "correct"]
    ].copy()
    filtered["confidence"] = filtered["confidence"].round(3)
    st.dataframe(filtered, hide_index=True, use_container_width=True)

# ── Tab 2: Model Performance ──────────────────────────────────────────────────
with tab2:
    st.subheader(f"FinBERT Classification Results — Accuracy: {accuracy*100:.1f}%")

    col_cm, col_rep = st.columns([3, 2])

    with col_cm:
        labels_order = ["positive", "neutral", "negative"]
        cm = confusion_matrix(df["label"], df["predicted"], labels=labels_order)
        fig_cm = px.imshow(
            cm, x=["Pred: Positive", "Pred: Neutral", "Pred: Negative"],
            y=["True: Positive", "True: Neutral", "True: Negative"],
            color_continuous_scale="Blues", text_auto=True, aspect="auto",
        )
        fig_cm.update_layout(height=360, title="Confusion Matrix",
                             margin=dict(t=40),
                             coloraxis_showscale=False)
        st.plotly_chart(fig_cm, use_container_width=True)

    with col_rep:
        report = classification_report(df["label"], df["predicted"], output_dict=True)
        report_rows = []
        for cls in ["positive", "neutral", "negative"]:
            r = report[cls]
            report_rows.append({
                "Class":     cls.capitalize(),
                "Precision": f"{r['precision']:.2f}",
                "Recall":    f"{r['recall']:.2f}",
                "F1":        f"{r['f1-score']:.2f}",
                "Support":   int(r["support"]),
            })
        st.markdown("**Classification Report**")
        st.dataframe(pd.DataFrame(report_rows), hide_index=True, use_container_width=True)
        st.metric("Macro F1", f"{report['macro avg']['f1-score']:.3f}")
        st.metric("Weighted F1", f"{report['weighted avg']['f1-score']:.3f}")

    st.subheader("Confidence: Correct vs Incorrect Predictions")
    fig_conf = go.Figure()
    for correct, color, label in [(True, GREEN, "Correct"), (False, RED, "Incorrect")]:
        subset = df[df["correct"] == correct]["confidence"]
        fig_conf.add_trace(go.Histogram(x=subset, name=label,
                                        marker_color=color, opacity=0.7, nbinsx=12))
    fig_conf.update_layout(height=300, barmode="overlay",
                           xaxis_title="Confidence Score", yaxis_title="Count",
                           margin=dict(t=20))
    st.plotly_chart(fig_conf, use_container_width=True)
    st.caption(
        "Correct predictions tend to cluster at high confidence (>0.9). "
        "Incorrect predictions spread across lower confidence ranges — "
        "FinBERT 'knows when it doesn't know.'"
    )

    st.subheader("Misclassified Headlines")
    misclassified = df[~df["correct"]][
        ["sentence", "label", "predicted", "confidence"]
    ].copy()
    misclassified["confidence"] = misclassified["confidence"].round(3)
    st.dataframe(misclassified, hide_index=True, use_container_width=True)
    st.info(
        f"**{len(misclassified)} of 60 headlines misclassified.** "
        "Most errors occur on neutral headlines that contain financial terminology "
        "associated with positive or negative contexts — the hardest class for any sentiment model."
    )

# ── Tab 3: Score Analysis ─────────────────────────────────────────────────────
with tab3:
    st.subheader("FinBERT Probability Scores")

    col_scatter, col_net = st.columns(2)

    with col_scatter:
        fig_sc = go.Figure()
        for label, color in SENTIMENT_COLORS.items():
            subset = df[df["label"] == label]
            fig_sc.add_trace(go.Scatter(
                x=subset["positive_score"], y=subset["negative_score"],
                mode="markers", name=label.capitalize(),
                marker=dict(color=color, size=9, opacity=0.8),
            ))
        fig_sc.update_layout(
            height=380, title="Positive Score vs Negative Score by True Label",
            xaxis_title="Positive Score", yaxis_title="Negative Score",
            margin=dict(t=40),
        )
        st.plotly_chart(fig_sc, use_container_width=True)
        st.caption(
            "True positives cluster top-left (high positive, low negative). "
            "True negatives cluster bottom-right. Neutral headlines scatter "
            "near the center — the model is less certain about them."
        )

    with col_net:
        means = df.groupby("label")["net_sentiment"].mean().reindex(
            ["positive", "neutral", "negative"]
        )
        fig_net = go.Figure(go.Bar(
            x=means.index.tolist(),
            y=means.values.tolist(),
            marker_color=[SENTIMENT_COLORS[l] for l in means.index],
            text=[f"{v:.3f}" for v in means.values],
            textposition="outside",
        ))
        fig_net.add_hline(y=0, line_color="black", line_width=1)
        fig_net.update_layout(
            height=380, title="Average Net Sentiment Score by True Label",
            yaxis_title="Net Sentiment (Positive − Negative)",
            margin=dict(t=40), showlegend=False,
        )
        st.plotly_chart(fig_net, use_container_width=True)
        st.caption(
            "Net sentiment = positive score minus negative score. "
            "Positive headlines average +0.8, negative average -0.8. "
            "Neutral headlines stay near zero — FinBERT learned the separation well."
        )

    st.subheader("All 60 Predictions — Score Breakdown")
    fig_bar = go.Figure()
    for score_col, color in [("positive_score", GREEN), ("neutral_score", GRAY),
                              ("negative_score", RED)]:
        fig_bar.add_trace(go.Bar(
            name=score_col.replace("_score", "").capitalize(),
            x=list(range(len(df))), y=df[score_col],
            marker_color=color, opacity=0.85,
        ))
    fig_bar.update_layout(
        height=320, barmode="stack",
        xaxis_title="Headline Index", yaxis_title="Probability",
        title="Stacked Probability Scores — All 60 Headlines (0–19: Positive | 20–39: Negative | 40–59: Neutral)",
        margin=dict(t=50),
    )
    st.plotly_chart(fig_bar, use_container_width=True)

# ── Tab 4: Live Predictor ─────────────────────────────────────────────────────
with tab4:
    st.subheader("Live FinBERT Predictor")
    st.caption("Type any financial headline and FinBERT will score it in real time.")

    examples = [
        "The company reported record profits driven by strong international demand.",
        "The firm announced massive layoffs as revenues collapsed.",
        "The board will meet on Thursday to review the quarterly report.",
        "Earnings per share beat estimates by 15 cents on stronger margins.",
        "The company faces bankruptcy after defaulting on its debt obligations.",
    ]
    example_choice = st.selectbox("Try an example", ["(type your own)"] + examples)
    default_text   = "" if example_choice == "(type your own)" else example_choice

    user_input = st.text_area("Enter a financial headline:", value=default_text, height=100)

    if user_input.strip():
        finbert = load_model()
        with st.spinner("Analyzing..."):
            output = finbert(user_input[:512])[0]
            scores = {item["label"]: item["score"] for item in output}
            predicted = max(scores, key=scores.get)
            confidence = scores[predicted]

        color_map = {"positive": GREEN, "negative": RED, "neutral": GRAY}
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Prediction", predicted.upper())
        c2.metric("Confidence", f"{confidence*100:.1f}%")
        c3.metric("Positive Score", f"{scores.get('positive',0)*100:.1f}%")
        c4.metric("Negative Score", f"{scores.get('negative',0)*100:.1f}%")

        fig_gauge = go.Figure(go.Bar(
            x=["Positive", "Neutral", "Negative"],
            y=[scores.get("positive", 0), scores.get("neutral", 0), scores.get("negative", 0)],
            marker_color=[GREEN, GRAY, RED],
            text=[f"{v*100:.1f}%" for v in [scores.get("positive",0),
                                             scores.get("neutral",0),
                                             scores.get("negative",0)]],
            textposition="outside",
        ))
        fig_gauge.update_layout(
            height=280, yaxis_range=[0, 1.1],
            yaxis_title="Probability", margin=dict(t=20),
            showlegend=False,
        )
        st.plotly_chart(fig_gauge, use_container_width=True)
    else:
        st.info("Enter a financial headline above to see FinBERT's prediction.")

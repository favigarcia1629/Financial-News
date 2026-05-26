# Financial News Sentiment Analyzer

**Can a BERT model pre-trained on financial text match human annotators?**

**[Live Dashboard →](https://financial-news-gutb5238uodhhdxmumfmsc.streamlit.app/)**

FinBERT (ProsusAI/finbert) applied to 60 labeled financial headlines from the Financial PhraseBank. Tests sentiment classification accuracy with a confusion matrix, confidence analysis, and a live real-time predictor.

---

## Results

| Metric | Score |
|---|---|
| **Accuracy** | **88.3%** |
| Macro F1 | 0.88 |
| Positive F1 | 0.93 |
| Negative F1 | 0.91 |
| Neutral F1 | 0.80 |

FinBERT correctly classified 53 of 60 headlines. Neutral is the hardest class — financial language associated with positive/negative events appears in neutral reporting contexts, which confuses the model.

---

## Key Findings

- **FinBERT achieves 88.3% accuracy** on a balanced 60-headline benchmark — strong performance without any fine-tuning on this specific dataset
- **Confidence correlates with correctness** — correct predictions cluster above 0.90 confidence; incorrect predictions are spread at lower confidence, showing the model "knows when it doesn't know"
- **Neutral is the hardest class** — most misclassifications involve neutral headlines that contain financial terminology (e.g. "acquisition," "restructuring") the model associates with sentiment
- **Net sentiment scores are well-separated** — positive headlines average +0.80 net sentiment, negative average -0.80, neutral near zero — clean separation despite a few edge cases
- **Live predictor** classifies any custom headline in real time with full probability scores

---

## Dashboard Tabs

| Tab | What It Shows |
|---|---|
| Dataset Overview | Sentiment distribution, sentence length histograms, full labeled dataset |
| Model Performance | Confusion matrix, classification report, confidence histogram, misclassified examples |
| Score Analysis | Positive vs negative score scatter, net sentiment by class, stacked probability breakdown |
| Live Predictor | Input any financial headline → real-time FinBERT classification with confidence scores |

---

## Dataset

**Source:** Financial PhraseBank (Malo et al., 2014) — a benchmark dataset of financial news sentences annotated by domain experts.

| Class | Count | Examples |
|---|---|---|
| Positive | 20 | "Net sales increased by 11.8% to EUR 598.4 mn." |
| Negative | 20 | "The company defaulted on a EUR 200 mn bond payment." |
| Neutral | 20 | "The company will release its quarterly results on November 15." |

---

## Model

**FinBERT** (ProsusAI/finbert) — BERT fine-tuned on ~50,000 financial news sentences. Outputs a probability distribution over three classes: positive, neutral, negative.

- Architecture: BERT-base (12 layers, 110M parameters)
- Pre-training domain: Financial news corpus
- No additional fine-tuning applied — zero-shot evaluation on this benchmark

---

## Run Locally

```bash
git clone https://github.com/favigarcia1629/Financial-News.git
cd Financial-News
pip install -r requirements.txt
streamlit run app.py
```

The FinBERT model (~438MB) downloads automatically from HuggingFace on first run and is cached locally.

---

## Tech Stack

| Tool | Purpose |
|---|---|
| transformers (HuggingFace) | FinBERT model loading and inference pipeline |
| torch | Model execution backend |
| scikit-learn | Confusion matrix and classification report |
| pandas / numpy | Data wrangling |
| Plotly | Interactive charts |
| Streamlit | Dashboard and live predictor |

*Data: Financial PhraseBank (Malo et al., 2014). Not financial advice — built for research and education.*

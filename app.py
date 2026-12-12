
import re
import os
import torch
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
import gradio as gr
import pandas as pd
from huggingface_hub import hf_hub_download

from transformers import (
    AutoTokenizer,
    AutoModelForTokenClassification,
    AutoModelForSequenceClassification
)

# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

MODEL_REPO = "madhubalakumar0725/absa-bert-models"
ATE_CHECKPOINT = "ate/best_absa_bert_weighted_finetuned.pt"
APC_CHECKPOINT = "apc/best_absa_bert_polarity_dropout_weighted_model.pt"

BASE_MODEL = "google-bert/bert-base-uncased"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ATE labels
label2id = {
    "O": 0,
    "B-ASP": 1,
    "I-ASP": 2
}

id2label = {v: k for k, v in label2id.items()}

# APC labels
id2polarity = {
    0: "positive",
    1: "negative",
    2: "neutral",
    3: "conflict"
}

# ==========================================
# 2. LOAD TOKENIZER AND MODELS
# ==========================================

print("Loading tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(
    BASE_MODEL,
    use_fast=True
)

print("Loading ATE model...")

ate_model = AutoModelForTokenClassification.from_pretrained(
    BASE_MODEL,
    num_labels=3,
    id2label=id2label,
    label2id=label2id
)

ate_state = torch.load(
    hf_hub_download(
        repo_id=MODEL_REPO,
        filename=ATE_CHECKPOINT
    ),
    map_location=device,
    weights_only=True
)

ate_model.load_state_dict(ate_state)
ate_model.to(device)
ate_model.eval()

print("Loading APC model...")

apc_model = AutoModelForSequenceClassification.from_pretrained(
    BASE_MODEL,
    num_labels=4
)

apc_state = torch.load(
    hf_hub_download(
        repo_id=MODEL_REPO,
        filename=APC_CHECKPOINT
    ),
    map_location=device,
    weights_only=True
)

apc_model.load_state_dict(apc_state)
apc_model.to(device)
apc_model.eval()

print(f"Models loaded successfully on {device}!")

# ==========================================
# 3. ASPECT TERM EXTRACTION
# ==========================================

def extract_aspects(text):

    encoding = tokenizer(
        text,
        return_tensors="pt",
        return_offsets_mapping=True,
        truncation=True,
        max_length=128
    )

    offsets = encoding.pop("offset_mapping")[0].tolist()

    model_inputs = {
        key: value.to(device)
        for key, value in encoding.items()
    }

    with torch.inference_mode():
        outputs = ate_model(**model_inputs)

    predictions = torch.argmax(
        outputs.logits,
        dim=-1
    )[0].cpu().tolist()

    aspects = []
    current_start = None
    current_end = None

    for pred, (start, end) in zip(predictions, offsets):

        # Ignore special tokens
        if start == end:
            continue

        label = id2label[pred]

        if label == "B-ASP":

            if current_start is not None:
                aspects.append({
                    "aspect": text[current_start:current_end],
                    "start": current_start,
                    "end": current_end
                })

            current_start = start
            current_end = end

        elif label == "I-ASP":

            if current_start is None:
                current_start = start

            current_end = end

        else:

            if current_start is not None:
                aspects.append({
                    "aspect": text[current_start:current_end],
                    "start": current_start,
                    "end": current_end
                })

                current_start = None
                current_end = None

    # Save final aspect if sentence ends with an aspect
    if current_start is not None:
        aspects.append({
            "aspect": text[current_start:current_end],
            "start": current_start,
            "end": current_end
        })

    return aspects


# ==========================================
# 4. ASPECT CONTEXT EXTRACTION
# ==========================================

def extract_aspect_context(text, aspect):

    sentences = re.split(
        r'(?<=[.!?])\s+',
        text.strip()
    )

    for sentence in sentences:

        if not re.search(
            r"\b" + re.escape(aspect) + r"\b",
            sentence,
            flags=re.IGNORECASE
        ):
            continue

        clauses = re.split(
            r"\b(?:but|however|although|though|whereas|while)\b",
            sentence,
            flags=re.IGNORECASE
        )

        for clause in clauses:

            if re.search(
                r"\b" + re.escape(aspect) + r"\b",
                clause,
                flags=re.IGNORECASE
            ):
                return clause.strip(" ,.")

    return text


# ==========================================
# 5. ASPECT POLARITY CLASSIFICATION
# ==========================================

def predict_polarity(context, aspect):

    encoding = tokenizer(
        context,
        aspect,
        return_tensors="pt",
        truncation=True,
        max_length=128
    )

    encoding = {
        key: value.to(device)
        for key, value in encoding.items()
    }

    with torch.inference_mode():
        outputs = apc_model(**encoding)

    probabilities = torch.softmax(
        outputs.logits,
        dim=-1
    )[0]

    predicted_class = torch.argmax(probabilities).item()

    sentiment = id2polarity[predicted_class]
    confidence = probabilities[predicted_class].item()

    return sentiment, confidence


# ==========================================
# 6. COMPLETE ABSA PIPELINE
# ==========================================

def analyze_review(review):

    if not review or not review.strip():
        return pd.DataFrame(
            columns=[
                "Aspect",
                "Context",
                "Sentiment",
                "Confidence"
            ]
        ), '<div class="status-pill">Please enter a customer review</div>', build_stats_html([])

    aspects = extract_aspects(review)

    if not aspects:
        return pd.DataFrame(
            columns=[
                "Aspect",
                "Context",
                "Sentiment",
                "Confidence"
            ]
        ), '<div class="status-pill">No aspects detected in this review</div>', build_stats_html([])

    results = []

    for item in aspects:

        aspect = item["aspect"]

        context = extract_aspect_context(
            review,
            aspect
        )

        sentiment, confidence = predict_polarity(
            context,
            aspect
        )

        results.append({
            "Aspect": aspect,
            "Context": context,
            "Sentiment": sentiment.capitalize(),
            "Confidence": f"{confidence:.2%}"
        })

    result_df = pd.DataFrame(results)

    summary = (
        '<div class="status-pill">'
        f"Analysis complete · {len(results)} aspect(s) detected"
        '</div>'
    )

    sentiments = [item["Sentiment"] for item in results]
    highest_confidence = max(
        (float(item["Confidence"].rstrip("%")) for item in results),
        default=0
    )
    stats_html = build_stats_html(
        sentiments,
        len(review.split()),
        highest_confidence
    )

    return result_df, summary, stats_html


def build_stats_html(sentiments, word_count=0, highest_confidence=0):
    counts = {
        "Positive": sentiments.count("Positive"),
        "Negative": sentiments.count("Negative"),
        "Neutral": sentiments.count("Neutral"),
        "Conflict": sentiments.count("Conflict")
    }

    return (
        '<div class="stats-row">'
        f'<div class="stat-card"><strong>{len(sentiments)}</strong><span>Aspects found</span></div>'
        f'<div class="stat-card"><strong>{counts["Positive"]}</strong><span>Positive</span></div>'
        f'<div class="stat-card"><strong>{counts["Negative"]}</strong><span>Negative</span></div>'
        f'<div class="stat-card"><strong>{highest_confidence:.2f}%</strong><span>Highest confidence</span></div>'
        '</div>'
    )


# ==========================================
# 7. GRADIO WEB INTERFACE
# ==========================================

custom_css = """
:root {
    color-scheme: light;
    --primary: #1d4ed8;
    --surface: #ffffff;
    --border: #cbd5e1;
    --text: #111827;
    --muted: #475569;
}
html, body {
    background: #f1f5f9 !important;
}
.gradio-container {
    max-width: 1180px !important;
    margin: auto !important;
    padding: 28px 20px 48px !important;
    background: #f1f5f9 !important;
    color: #111827 !important;
    color-scheme: light !important;
    --body-background-fill: #f1f5f9;
    --body-text-color: #111827;
    --block-background-fill: #ffffff;
    --block-label-text-color: #111827;
    --input-background-fill: #ffffff;
    --input-text-color: #111827;
    --button-primary-background-fill: #1d4ed8;
    --button-primary-text-color: #ffffff;
}
.gradio-container :is(div, h1, h2, h3, h4, p, li, label, span, strong, small) {
    color: #111827 !important;
}
.gradio-container :is(.prose, .markdown, .wrap) {
    color: #111827 !important;
}
.gradio-container :is(input, textarea, select, [role="textbox"]) {
    background: #ffffff !important;
    color: #111827 !important;
    border-color: #94a3b8 !important;
}
.gradio-container :is(input, textarea, select)::placeholder {
    color: #64748b !important;
    opacity: 1 !important;
}
.gradio-container :is(input, textarea, select):focus {
    border-color: #1d4ed8 !important;
    box-shadow: 0 0 0 3px rgb(29 78 216 / 18%) !important;
}
.gradio-container button {
    background: #ffffff !important;
    color: #1e293b !important;
    border-color: #94a3b8 !important;
}
.gradio-container button.primary {
    background: #1d4ed8 !important;
    border-color: #1d4ed8 !important;
    color: #ffffff !important;
}
.gradio-container button.primary :is(span, svg) {
    color: #ffffff !important;
}
.gradio-container table,
.gradio-container th,
.gradio-container td {
    color: #111827 !important;
    background: #ffffff !important;
    border-color: #cbd5e1 !important;
}
.gradio-container th {
    background: #e2e8f0 !important;
    font-weight: 700 !important;
}
.gradio-container a {
    color: #1d4ed8 !important;
}
#main-title {
    text-align: center;
    padding: 18px 24px 12px;
    color: #111827 !important;
}
#main-title h1 {
    margin-bottom: 8px;
    color: #111827 !important;
    letter-spacing: -0.03em;
}
#main-title p {
    color: #334155 !important;
    font-size: 1.05rem;
}
.hero-card {
    border: 1px solid #cbd5e1;
    background: #ffffff !important;
    border-radius: 20px;
}
.workspace-card {
    border: 1px solid #cbd5e1;
    border-radius: 16px;
    background: #ffffff !important;
    padding: 16px;
}
.stats-row {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 12px;
    margin: 12px 0 16px;
}
.stat-card {
    border: 1px solid #cbd5e1;
    border-radius: 14px;
    background: #ffffff !important;
    padding: 14px 16px;
}
.stat-card strong {
    display: block;
    font-size: 1.5rem;
    line-height: 1.2;
    color: #111827 !important;
}
.stat-card span {
    color: #475569 !important;
    font-size: 0.85rem;
}
.status-pill {
    display: inline-flex;
    align-items: center;
    border-radius: 999px;
    padding: 7px 12px;
    background: #dbeafe;
    color: #1e3a8a !important;
    font-weight: 600;
    margin-bottom: 12px;
}
.footer-note {
    text-align: center;
    color: #475569 !important;
    padding-top: 8px;
}
.stats-output {
    color: #111827 !important;
}
.status-pill {
    color: #1e3a8a !important;
}
@media (max-width: 700px) {
    .stats-row { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .gradio-container { padding: 12px 8px 32px !important; }
}
"""

examples = [
    ["The food was delicious, but the service was very slow."],
    ["The laptop has excellent battery life and a beautiful display."],
    ["The camera quality is poor, but the phone design is amazing."],
    ["The restaurant atmosphere was excellent and the staff were friendly."]
]

with gr.Blocks(
    theme=gr.themes.Soft(
        primary_hue="blue",
        secondary_hue="slate",
        neutral_hue="slate"
    ),
    css=custom_css,
    title="Aspect-Based Sentiment Analysis"
) as demo:

    with gr.Column(elem_classes=["hero-card"]):
        gr.Markdown(
            """
            # Customer Sentiment Intelligence

            **Aspect-level review analysis powered by fine-tuned BERT models**
            """,
            elem_id="main-title"
        )

    with gr.Row():
        with gr.Column(scale=2, elem_classes=["workspace-card"]):
            gr.Markdown("### Review input")
            review_input = gr.Textbox(
                label="Customer review",
                placeholder="Paste or type a customer review...",
                lines=7,
                max_lines=12
            )

            with gr.Row():
                analyze_button = gr.Button(
                    "Analyze sentiment",
                    variant="primary",
                    size="lg"
                )
                clear_button = gr.Button(
                    "Clear",
                    variant="secondary",
                    size="lg"
                )

            gr.Examples(
                examples=examples,
                inputs=review_input,
                label="Try an example"
            )

        with gr.Column(scale=1, elem_classes=["workspace-card"]):
            gr.Markdown(
                """
                ### How it works

                **1. Extract aspects**  
                Identify products, services, and features mentioned in the review.

                **2. Isolate context**  
                Match each aspect with the sentence or clause that describes it.

                **3. Classify sentiment**  
                Predict positive, negative, neutral, or conflicting sentiment.

                ---

                **Model stack**

                BERT for token and sequence classification
                """
            )

    gr.Markdown("## Analysis results")

    stats_output = gr.HTML(
        build_stats_html([]),
        elem_classes=["stats-output"]
    )

    status_output = gr.HTML(
        '<div class="status-pill">Ready to analyze</div>'
    )

    results_output = gr.Dataframe(
        headers=[
            "Aspect",
            "Context",
            "Sentiment",
            "Confidence"
        ],
        label="Aspect-level sentiment",
        interactive=False,
        wrap=True
    )

    analyze_button.click(
        fn=analyze_review,
        inputs=review_input,
        outputs=[
            results_output,
            status_output,
            stats_output
        ],
        show_progress="full"
    )

    review_input.submit(
        fn=analyze_review,
        inputs=review_input,
        outputs=[
            results_output,
            status_output,
            stats_output
        ],
        show_progress="full"
    )

    def clear_results():
        empty_df = pd.DataFrame(
            columns=["Aspect", "Context", "Sentiment", "Confidence"]
        )
        return (
            "",
            empty_df,
            '<div class="status-pill">Ready to analyze</div>',
            build_stats_html([])
        )

    clear_button.click(
        fn=clear_results,
        inputs=None,
        outputs=[
            review_input,
            results_output,
            status_output,
            stats_output
        ]
    )

    gr.Markdown(
        """
        <div class="footer-note">
        Powered by PyTorch and Hugging Face Transformers · Aspect Term Extraction + Aspect Polarity Classification
        </div>
        """)


# ==========================================
# 8. LAUNCH APPLICATION
# ==========================================

if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", 10000))
    )

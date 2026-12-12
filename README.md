# Aspect-Based Customer Sentiment Analysis (ABSA)

An NLP and Deep Learning project that analyzes customer reviews by identifying individual aspects and predicting the sentiment associated with each aspect.

## Overview

Traditional sentiment analysis classifies an entire review as positive, negative, or neutral. However, a single review can contain different opinions about different aspects of a product or service.

For example:

> "The battery life is excellent, but the camera quality is poor."

This project identifies individual aspects and predicts their corresponding sentiments.

**Expected output:**
- Battery life → Positive
- Camera quality → Negative

## Key Features

- Aspect Term Extraction (ATE)
- Aspect Polarity Classification (APC)
- Aspect-level sentiment analysis
- Deep Learning-based NLP models
- Interactive Gradio web interface
- Support for product and restaurant reviews

## Model Architecture

The project uses two independently fine-tuned BERT models.

### 1. Aspect Term Extraction (ATE)

- Model: BERT
- Task: Token Classification
- Approach: BIO tagging
- Identifies aspect terms from customer reviews.

Example:

```text
Review: The battery life is excellent.

battery  → B-ASP
life     → I-ASP
```

### 2. Aspect Polarity Classification (APC)

- Model: BERT
- Task: Sequence Classification
- Predicts the sentiment polarity of extracted aspects.
- Sentiment classes:
  - Positive
  - Negative
  - Neutral
  - Conflict

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Deep Learning | PyTorch |
| NLP | Hugging Face Transformers |
| Pretrained Model | BERT Base Uncased |
| Data Processing | Pandas, NumPy |
| Evaluation | Scikit-learn, SeqEval |
| Web Interface | Gradio |
| Model Hosting | Hugging Face Hub |

## Dataset

This project uses the SemEval 2014 Task 4 datasets.

- Laptop Reviews
- Restaurant Reviews

The datasets contain aspect terms and their associated sentiment polarities.

## Project Structure

```text
Customer-Sentiment-Analysis/
│
├── app.py
├── requirements.txt
├── .python-version
│
├── dataset/
│   └── raw/
│       ├── laptop/
│       └── restaurant/
│
├── notebooks/
│   ├── data_preprocessing.ipynb
│   ├── ate_model.ipynb
│   └── apc_model.ipynb
│
└── README.md
```

*The structure above is a suggested organization; adjust it to match your actual repository.*

## Hugging Face Models

The trained model checkpoints are hosted on Hugging Face Hub.

**Model Repository:**  
https://huggingface.co/madhubalakumar0725/absa-bert-models

The repository contains:

```text
ate/
└── best_absa_bert_weighted_finetuned.pt

apc/
└── best_absa_bert_polarity_dropout_weighted_model.pt
```

## Installation and Usage

### 1. Clone the repository

```bash
git clone https://github.com/Madhubalakumar07/Customer-Sentiment-Analysis.git

cd Customer-Sentiment-Analysis
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the application

```bash
python app.py
```

Open the local Gradio application in your browser.

```text
http://127.0.0.1:7860
```

## Project Workflow

1. Input a customer review.
2. Tokenize and preprocess the review.
3. ATE model identifies aspect terms.
4. Extracted aspects are passed to the APC model.
5. APC predicts the sentiment for each aspect.
6. Display aspect-level sentiment results through Gradio.

## Evaluation Metrics

The models can be evaluated using:

**ATE**
- Precision
- Recall
- F1-score

**APC**
- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

## Future Improvements

- Support multilingual customer reviews.
- Improve aspect extraction for complex sentences.
- Add explainable AI visualizations.
- Extend the system to additional product categories.
- Optimize inference performance.

## Author

**Madhubalakumar S.**

- GitHub: https://github.com/Madhubalakumar07
- LinkedIn: https://www.linkedin.com/in/madhubalakumar-s-9a4b00329/

---

*Built using PyTorch, BERT, Hugging Face Transformers, and Gradio.*

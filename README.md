# Movie Review Sentiment Classifier

A supervised machine learning project that classifies movie reviews as **positive** or **negative** using TF-IDF text features and linear classification models.

The project compares a majority-class baseline, Multinomial Naive Bayes, and Logistic Regression on the NLTK/Cornell Movie Reviews corpus. The best model is saved and exposed through a small command-line prediction script.

## Highlights

- Built a binary sentiment classifier for movie review text.
- Converted raw reviews into TF-IDF unigram and bigram features.
- Compared a baseline model, Multinomial Naive Bayes, and Logistic Regression.
- Evaluated models using accuracy, precision, recall, and F1-score.
- Saved the trained model and vectorizer for reusable command-line prediction.

## Dataset

The project uses the NLTK/Cornell Movie Reviews corpus, which contains 2,000 labeled movie reviews:

- 1,000 positive reviews
- 1,000 negative reviews

The dataset was shuffled with a fixed random seed and split into an 80/20 train-test split.

## Results

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.8450 | 0.8520 | 0.8350 | 0.8434 |
| Multinomial Naive Bayes | 0.8075 | 0.8289 | 0.7750 | 0.8010 |
| Majority-class baseline | 0.5000 | 0.0000 | 0.0000 | 0.0000 |

Logistic Regression was selected as the best-performing model based on overall test performance.

## Project Structure

```text
movie-review-sentiment-classifier/
├── README.md
├── requirements.txt
├── predict.py
├── models/
│   ├── sentiment_model.pkl
│   └── vectorizer.pkl
├── notebooks/
│   └── sentiment_classification.ipynb
└── docs/
    ├── project_summary.md
    └── resume_entry.md
```

## How to Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Run a prediction using the saved model:

```bash
python predict.py "This movie was exciting, emotional, and beautifully acted."
```

Example output:

```text
Prediction: positive
Confidence: 0.528
```

To retrain the model, open and run:

```text
notebooks/sentiment_classification.ipynb
```

## Methods

The model pipeline uses:

- TF-IDF vectorization
- English stop-word removal
- unigram and bigram features
- maximum feature size of 20,000
- stratified 80/20 train-test split
- Logistic Regression with regularization

## Limitations

This project uses a classic supervised machine learning approach rather than a transformer-based language model. It is designed to demonstrate text preprocessing, baseline comparison, model evaluation, and reusable prediction workflows, not state-of-the-art sentiment classification performance.

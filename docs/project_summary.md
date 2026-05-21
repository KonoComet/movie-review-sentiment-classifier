# Project Summary

This project builds a binary sentiment classifier for movie reviews. It uses the NLTK/Cornell Movie Reviews corpus, converts review text into TF-IDF features, and compares three models: a majority-class baseline, Multinomial Naive Bayes, and Logistic Regression.

Logistic Regression achieved the strongest test performance with 84.5% accuracy and an F1-score of 0.8434. The trained model and vectorizer are saved and can be reused through `predict.py`.

## Technical Focus

- Natural language processing
- TF-IDF feature engineering
- Supervised classification
- Baseline comparison
- Model evaluation
- Command-line inference

## Future Improvements

- Add error analysis for misclassified reviews
- Compare TF-IDF models with transformer embeddings
- Add a lightweight web demo
- Support neutral or mixed sentiment labels
- Calibrate confidence scores

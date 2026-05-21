# Command-line sentiment prediction script.
# Usage: python predict.py "This movie was excellent and moving."
# The saved model and vectorizer are stored in the models/ directory.

import argparse

import joblib
import numpy as np


def predict_sentiment(review_text, model_path='models/sentiment_model.pkl', vectorizer_path='models/vectorizer.pkl'):
    model = joblib.load(model_path)
    vectorizer = joblib.load(vectorizer_path)
    features = vectorizer.transform([review_text])
    prediction = model.predict(features)[0]

    confidence = None
    if hasattr(model, 'predict_proba'):
        confidence = float(np.max(model.predict_proba(features)[0]))

    return prediction, confidence


def main():
    parser = argparse.ArgumentParser(description='Predict sentiment for a movie review.')
    parser.add_argument('review', type=str, help='Movie review text to classify')
    args = parser.parse_args()

    prediction, confidence = predict_sentiment(args.review)
    print(f'Prediction: {prediction}')
    if confidence is not None:
        print(f'Confidence: {confidence:.3f}')


if __name__ == '__main__':
    main()

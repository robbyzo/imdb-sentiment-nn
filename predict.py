"""Classify one English movie review with the published model."""

import argparse
import json
from pathlib import Path

import torch

from sentiment import clean_review, load_vectorizer, make_model


def predict(text, model_dir):
    config = json.loads((model_dir / 'config.json').read_text(encoding='utf-8'))
    vectorizer = load_vectorizer(model_dir / 'vectorizer.pkl')
    model = make_model(config['input_size'], config['hidden_size'], config['dropout'])
    model.load_state_dict(torch.load(model_dir / 'model.pt', map_location='cpu', weights_only=True))
    model.eval()
    features = vectorizer.transform([text])
    with torch.inference_mode():
        probabilities = model(torch.from_numpy(features.toarray())).softmax(dim=1)[0]
    label = probabilities.argmax().item()
    return {'label': config['labels'][label], 'score': probabilities[label].item()}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('review')
    parser.add_argument('--model-dir', type=Path, default=Path(__file__).resolve().parent / 'model')
    args = parser.parse_args()
    review = clean_review(args.review)
    if not review:
        parser.error('review must contain text')
    print(json.dumps(predict(review, args.model_dir)))

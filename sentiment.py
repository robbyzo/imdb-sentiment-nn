"""Shared preprocessing, model definition, and artifact decoding."""

import html
import pickle
import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from torch import nn

LABELS = ('negative', 'positive')
VECTORIZER_OPTIONS = {
    'ngram_range': (1, 2),
    'min_df': 2,
    'max_features': 20_000,
    'sublinear_tf': True,
    'dtype': np.float32,
    'strip_accents': 'unicode',
}


def clean_review(review: str) -> str:
    review = html.unescape(review)
    return ' '.join(re.sub(r'<[^>]*>', ' ', review).split())


def make_model(input_size: int, hidden_size: int, dropout: float) -> nn.Module:
    return nn.Sequential(
        nn.Linear(input_size, hidden_size),
        nn.ReLU(),
        nn.Dropout(dropout),
        nn.Linear(hidden_size, len(LABELS)),
    )


class VectorizerStateReader(pickle.Unpickler):
    """Read the vocabulary and IDF values without importing Python classes."""

    def find_class(self, module, name):
        raise pickle.UnpicklingError('Only data-only vectorizer state is supported')


def load_vectorizer(path) -> TfidfVectorizer:
    with path.open('rb') as stream:
        state = VectorizerStateReader(stream).load()
    vectorizer = TfidfVectorizer(**VECTORIZER_OPTIONS, vocabulary=state['vocabulary'])
    vectorizer.idf_ = np.asarray(state['idf'], dtype=np.float32)
    return vectorizer

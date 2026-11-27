"""Train and evaluate a TF-IDF neural sentiment classifier on CPU."""

import argparse
from copy import deepcopy
import csv
import hashlib
import json
import os
from pathlib import Path
import pickle

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
import torch
from torch import nn

from data.prepare import CSV_SHA256, DATASET_SOURCE
from sentiment import LABELS, VECTORIZER_OPTIONS, clean_review, make_model

ROOT = Path(__file__).resolve().parent
SEED = 42
BATCH_SIZE = 128
HIDDEN_SIZE = 128
DROPOUT = 0.4
EPOCHS = 10
LABEL_IDS = {'negative': 0, 'positive': 1, '0': 0, '1': 1}


def read_splits(path):
    splits = {'train': ([], []), 'test': ([], [])}
    seen = set()
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        columns = {name.strip().lower(): name for name in (reader.fieldnames or [])}
        review_column = columns.get('review') or columns.get('text')
        label_column = columns.get('sentiment') or columns.get('label')
        split_column = columns.get('split')
        if not review_column or not label_column:
            raise ValueError('CSV needs review/text and sentiment/label columns')
        rows = []
        for row in reader:
            review = clean_review(row[review_column] or '')
            label = (row[label_column] or '').strip().lower()
            split = (row[split_column] or '').strip().lower() if split_column else 'train'
            if not review or label not in LABEL_IDS or split not in splits:
                raise ValueError(f'Invalid review, sentiment or split near CSV line {reader.line_num}')
            rows.append((split, review, LABEL_IDS[label]))

    # Give test reviews priority when removing duplicates across splits.
    for split, review, label in sorted(rows, key=lambda row: row[0]):
        key = review.casefold()
        if key in seen:
            continue
        seen.add(key)
        texts, labels = splits[split]
        texts.append(review)
        labels.append(label)

    train_texts, train_labels = splits['train']
    test_texts, test_labels = splits['test']
    if not split_column:
        train_texts, test_texts, train_labels, test_labels = train_test_split(
            train_texts, train_labels, test_size=0.2, stratify=train_labels, random_state=SEED,
        )
    if set(train_labels) != {0, 1} or set(test_labels) != {0, 1}:
        raise ValueError('Training and test splits must contain both sentiment classes')
    train_texts, val_texts, train_labels, val_labels = train_test_split(
        train_texts, train_labels, test_size=0.125, stratify=train_labels, random_state=SEED,
    )
    return (train_texts, train_labels), (val_texts, val_labels), (test_texts, test_labels)


@torch.inference_mode()
def evaluate(model, features, labels, loss_function):
    model.eval()
    predictions = []
    total_loss = 0.0
    for start in range(0, len(labels), BATCH_SIZE):
        batch = slice(start, start + BATCH_SIZE)
        targets = labels[batch]
        logits = model(torch.from_numpy(features[batch].toarray()))
        total_loss += loss_function(logits, targets).item() * len(targets)
        predictions.extend(logits.argmax(dim=1).tolist())
    return total_loss / len(labels), predictions


def train(data_path, output):
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    (train_texts, train_labels), (val_texts, val_labels), (test_texts, test_labels) = (
        read_splits(data_path)
    )
    vectorizer = TfidfVectorizer(**VECTORIZER_OPTIONS)
    train_features = vectorizer.fit_transform(train_texts)
    val_features = vectorizer.transform(val_texts)
    train_targets = torch.tensor(train_labels)
    val_targets = torch.tensor(val_labels)
    model = make_model(train_features.shape[1], HIDDEN_SIZE, DROPOUT)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    loss_function = nn.CrossEntropyLoss()
    best_loss = float('inf')
    history = []

    for epoch in range(1, EPOCHS + 1):
        model.train()
        order = torch.randperm(len(train_targets))
        for indices in order.split(BATCH_SIZE):
            features = torch.from_numpy(train_features[indices.numpy()].toarray())
            optimizer.zero_grad(set_to_none=True)
            loss = loss_function(model(features), train_targets[indices])
            loss.backward()
            optimizer.step()
        val_loss, _ = evaluate(model, val_features, val_targets, loss_function)
        if not torch.isfinite(torch.tensor(val_loss)):
            raise ValueError('Validation loss became non-finite')
        history.append({'epoch': epoch, 'loss': val_loss})
        print(f'Epoch {epoch:02d}/{EPOCHS} validation loss: {val_loss:.4f}', flush=True)
        if val_loss < best_loss:
            best_loss = val_loss
            best_epoch = epoch
            best_weights = deepcopy(model.state_dict())

    model.load_state_dict(best_weights)
    test_features = vectorizer.transform(test_texts)
    test_loss, predictions = evaluate(model, test_features, torch.tensor(test_labels), loss_function)
    report = classification_report(
        test_labels, predictions, target_names=LABELS, output_dict=True, zero_division=0,
    )
    with data_path.open('rb') as stream:
        data_sha256 = hashlib.file_digest(stream, 'sha256').hexdigest()
    config = {
        'architecture': 'TF-IDF + Linear/ReLU/Dropout/Linear',
        'input_size': train_features.shape[1],
        'hidden_size': HIDDEN_SIZE,
        'dropout': DROPOUT,
        'labels': LABELS,
        'seed': SEED,
        'dataset': data_path.name,
        'dataset_sha256': data_sha256,
        'dataset_source': DATASET_SOURCE if data_sha256 == CSV_SHA256 else None,
        'github_repository': os.getenv('GITHUB_REPOSITORY'),
        'github_sha': os.getenv('GITHUB_SHA'),
    }
    metrics = {
        'train_samples': len(train_labels), 'validation_samples': len(val_labels),
        'test_samples': len(test_labels), 'selected_epoch': best_epoch, 'test_loss': test_loss,
        'accuracy': report['accuracy'], 'macro_f1': report['macro avg']['f1-score'],
        'confusion_matrix': confusion_matrix(test_labels, predictions, labels=[0, 1]).tolist(),
        'classification_report': report, 'validation_history': history,
    }

    output.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), output / 'model.pt')
    # Scikit-learn can use NumPy scalars as indices after pruning the vocabulary.
    vocabulary = {term: int(index) for term, index in vectorizer.vocabulary_.items()}
    with (output / 'vectorizer.pkl').open('wb') as stream:
        pickle.dump(
            {'vocabulary': vocabulary, 'idf': vectorizer.idf_.tolist()},
            stream,
        )
    for filename, payload in [('config.json', config), ('metrics.json', metrics)]:
        (output / filename).write_text(json.dumps(payload, indent=2) + '\n', encoding='utf-8')
    print(f"Test accuracy: {metrics['accuracy']:.2%}. Macro F1: {metrics['macro_f1']:.4f}.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT / 'data' / 'imdb_balanced_10k.csv')
    parser.add_argument('--output', type=Path, default=ROOT / 'model')
    args = parser.parse_args()
    train(args.data, args.output)

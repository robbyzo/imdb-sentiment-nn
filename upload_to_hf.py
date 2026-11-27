"""Publish the CI-generated model and evaluation to Hugging Face Hub."""

import json
import os
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi
from huggingface_hub.errors import RepositoryNotFoundError

MODEL_DIR = Path(__file__).resolve().parent / 'model'
FILES = ['model.pt', 'vectorizer.pkl', 'config.json', 'metrics.json']


def model_card(config, metrics, repo_id):
    repository = config['github_repository']
    commit = config['github_sha']
    dataset_source = config['dataset_source']
    return f"""---
language: en
library_name: pytorch
pipeline_tag: text-classification
tags:
- sentiment-analysis
- imdb
- tf-idf
---

# IMDb Review Sentiment Classifier

A TF-IDF unigram/bigram vectorizer and a PyTorch feedforward classifier predict
negative or positive sentiment for English movie reviews.

GitHub Actions trained and published these files from
[GitHub commit `{commit[:7]}`](https://github.com/{repository}/commit/{commit}).
See the [project repository](https://github.com/{repository}) for training and inference code.

| Held-out test metric | Value |
| --- | ---: |
| Reviews | {metrics['test_samples']:,} |
| Accuracy | {metrics['accuracy']:.2%} |
| Macro F1 | {metrics['macro_f1']:.4f} |

The model was trained on the [course-provided IMDb CSV]({dataset_source}).
The vocabulary is fitted on the training data, and the best epoch is selected by
validation loss. See `metrics.json` for the per-class scores and confusion matrix.

## Inference

Clone the GitHub repository, install its dependencies, and run the following
commands from the project directory:

```sh
hf download {repo_id} model.pt vectorizer.pkl config.json --local-dir model
python predict.py "The cast was excellent and the story kept me interested."
```

This classifier is intended for English movie reviews. It is less suited to
sarcasm, mixed sentiment, or text from other domains. The score is an uncalibrated
softmax probability.
"""


def publish():
    token = os.getenv('HF_TOKEN')
    if not token:
        raise SystemExit('Set the HF_TOKEN Actions secret before publishing the model.')
    api = HfApi(token=token)
    repo_id = os.getenv('HF_REPO_ID')
    if not repo_id:
        repo_id = f"{api.whoami()['name']}/imdb-sentiment-nn"
    config = json.loads((MODEL_DIR / 'config.json').read_text(encoding='utf-8'))
    metrics = json.loads((MODEL_DIR / 'metrics.json').read_text(encoding='utf-8'))
    if config['github_sha'] != os.environ['GITHUB_SHA']:
        raise SystemExit('The model was not trained from the current GitHub commit.')
    if not config['dataset_source']:
        raise SystemExit('The model was not trained on the verified course dataset.')
    operations = [
        CommitOperationAdd(path_in_repo=name, path_or_fileobj=MODEL_DIR / name) for name in FILES
    ]
    operations.append(
        CommitOperationAdd(
            path_in_repo='README.md',
            path_or_fileobj=model_card(config, metrics, repo_id).encode('utf-8'),
        )
    )
    try:
        api.repo_info(repo_id=repo_id, repo_type='model')
    except RepositoryNotFoundError:
        api.create_repo(repo_id=repo_id, repo_type='model', private=False, exist_ok=True)
    commit = api.create_commit(
        repo_id=repo_id,
        repo_type='model',
        operations=operations,
        commit_message=f"Publish model from GitHub {config['github_sha'][:7]}",
    )
    print(f'Model files: https://huggingface.co/{repo_id}/tree/main')
    print(f'Hub commit: {commit.commit_url}')


if __name__ == '__main__':
    publish()

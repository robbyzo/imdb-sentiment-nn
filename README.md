# IMDb Review Sentiment Classifier

Yiwei Zou (邹一苇) · Machine learning CI/CD course project

This project classifies English movie reviews as positive or negative. It uses
TF-IDF unigram and bigram features with a PyTorch feedforward network. GitHub
Actions prepares the data, trains and evaluates the classifier on CPU, tests
inference, and publishes the artifacts to Hugging Face on pushes to `main` or
`master`. Use the [Actions tab](../../actions) to inspect the run and its
`imdb-sentiment-model` artifact.

## Dataset and evaluation

The [data preparation script](data/prepare.py) samples 10,000 balanced reviews from
the [Stanford Large Movie Review Dataset](https://ai.stanford.edu/~amaas/data/sentiment/).
The model uses 7,000 reviews for fitting, 1,000 for validation, and 2,000 held-out
reviews from Stanford's original test split. Training fits the vocabulary and
IDF values on the 7,000 training reviews. The epoch with the lowest validation
loss is evaluated on the test split. `metrics.json` reports accuracy, macro F1,
per-class scores, and the confusion matrix.

## Inference

Use Python 3.11. Download `model.pt`, `vectorizer.pkl` and `config.json` from the
Hugging Face model repository linked in the Actions publish step, or extract them
from the GitHub Actions artifact. Place the files in `model/` and run:

```sh
python -m pip install -r requirements.txt
python predict.py "The cast was excellent and the story kept me interested."
```

The score is a softmax probability. The model is intended for English movie
reviews and may misclassify sarcasm or mixed sentiment.

## CI/CD setup

Create a Hugging Face model repository named `imdb-sentiment-nn`. In GitHub
Settings → Secrets and variables → Actions, set `HF_TOKEN` to a Hugging Face
token with write access to that model repository. The workflow defaults to
`<Hugging Face account>/imdb-sentiment-nn`. Set the Actions variable
`HF_REPO_ID` if the destination uses another owner or name.

The workflow publishes `model.pt`, `vectorizer.pkl`, `config.json`,
`metrics.json` and the model card in a single Hub commit. The configuration
records the GitHub commit and training CSV digest.

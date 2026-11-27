# IMDb data

`python data/prepare.py` creates `data/imdb_balanced_10k.csv` from the [Stanford Large Movie Review Dataset](https://ai.stanford.edu/~amaas/data/sentiment/). The script verifies the source archive SHA-256 and samples 4,000 reviews per class from Stanford's training split and 1,000 per class from its test split, using seed 42. It filters exact duplicate text, prioritizing the held-out test set. The CSV columns are `review`, `sentiment`, and `split`.

The dataset is downloaded during the build. The GitHub repository and Hugging Face model repository publish the preparation code and model artifacts.

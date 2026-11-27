"""Create the balanced 10,000-review dataset, preserving the original IMDb split."""

import csv
import hashlib
import html
from pathlib import Path
import random
import re
import shutil
import tarfile
import time
from urllib.request import urlopen

DIRECTORY = Path(__file__).resolve().parent
CSV_PATH = DIRECTORY / 'imdb_balanced_10k.csv'
ARCHIVE_PATH = DIRECTORY / 'aclImdb_v1.tar.gz'
URL = 'https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz'
SHA256 = 'c40f74a18d3b61f90feba1e17730e0d38e8b97c05fde7008942e91923d1658fe'
SPLITS = {'test': 1000, 'train': 4000}
LABELS = {'neg': 'negative', 'pos': 'positive'}
MEMBER = re.compile(r'aclImdb/(train|test)/(neg|pos)/[^/]+\.txt')


def file_digest(path: Path) -> str:
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def fetch_archive() -> None:
    if ARCHIVE_PATH.is_file() and file_digest(ARCHIVE_PATH) == SHA256:
        return
    temporary = ARCHIVE_PATH.with_suffix('.gz.part')
    for attempt in range(3):
        try:
            with urlopen(URL, timeout=45) as source, temporary.open('wb') as target:
                shutil.copyfileobj(source, target)
            if file_digest(temporary) != SHA256:
                raise ValueError('IMDb archive SHA-256 differs from the published checksum')
            temporary.replace(ARCHIVE_PATH)
            return
        except OSError:
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)
        finally:
            temporary.unlink(missing_ok=True)


def prepare() -> None:
    fetch_archive()
    reviews = {(split, label): [] for split in SPLITS for label in LABELS}
    with tarfile.open(ARCHIVE_PATH, 'r:gz') as archive:
        for member in archive:
            match = MEMBER.fullmatch(member.name)
            if member.isfile() and match:
                with archive.extractfile(member) as stream:
                    review = stream.read().decode('utf-8')
                reviews[match.groups()].append((member.name, review))

    rng = random.Random(42)
    seen = set()
    data = []
    for split, requested in SPLITS.items():
        for label, sentiment in LABELS.items():
            candidates = sorted(reviews[split, label])
            rng.shuffle(candidates)
            count = 0
            for _, review in candidates:
                normalized = re.sub(r'<br\s*/?>', ' ', html.unescape(review), flags=re.I)
                key = ' '.join(normalized.casefold().split())
                if key and key not in seen:
                    data.append((review, sentiment, split))
                    seen.add(key)
                    count += 1
                    if count == requested:
                        break
            if count != requested:
                raise ValueError(f'Not enough distinct {split}/{label} reviews')

    temporary = CSV_PATH.with_suffix('.csv.part')
    with temporary.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['review', 'sentiment', 'split'])
        writer.writerows(data)
    temporary.replace(CSV_PATH)
    print(f'Prepared {len(data):,} reviews in {CSV_PATH.name}.')


if __name__ == '__main__':
    if CSV_PATH.is_file():
        print(f'Using existing {CSV_PATH.name}.')
    else:
        prepare()

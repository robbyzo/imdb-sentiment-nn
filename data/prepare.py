"""Fetch and verify the exact IMDb CSV supplied with the course."""

import hashlib
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

CSV_PATH = Path(__file__).resolve().parent / 'imdb_balanced_10k.csv'
COURSE_URL = 'https://gitee.com/lundechen/data_engineering_master_2026_fall'
COURSE_COMMIT = 'cf10d7b5c0ba417c76723e34de49d3512766748e'
COURSE_PATH = 'session-400/datasets/imdb_balanced_10k.csv'
DATASET_SOURCE = f'{COURSE_URL}/blob/{COURSE_COMMIT}/{COURSE_PATH}'
CSV_SHA256 = '02fe0c2bbd68cdb6998d45e7a64f216e455b0927db9241dd784dfcdb40341572'


def prepare(destination: Path = CSV_PATH) -> None:
    if destination.is_file() and hashlib.sha256(destination.read_bytes()).hexdigest() == CSV_SHA256:
        print(f'Using verified course dataset {destination.name}.')
        return

    with TemporaryDirectory(prefix='course-imdb-') as checkout:
        git = ['git', '-C', checkout]
        subprocess.run([*git, 'init', '--quiet'], check=True, timeout=30)
        subprocess.run([*git, 'remote', 'add', 'origin', f'{COURSE_URL}.git'], check=True, timeout=30)
        subprocess.run(
            [*git, 'fetch', '--quiet', '--depth=1', '--filter=blob:none', 'origin', COURSE_COMMIT],
            check=True,
            timeout=120,
        )
        data = subprocess.check_output(
            [*git, 'cat-file', 'blob', f'{COURSE_COMMIT}:{COURSE_PATH}'], timeout=120,
        )

    if hashlib.sha256(data).hexdigest() != CSV_SHA256:
        raise ValueError('Course IMDb CSV does not match the expected SHA-256')
    temporary = destination.with_suffix('.csv.part')
    temporary.write_bytes(data)
    temporary.replace(destination)
    print(f'Prepared verified course dataset {destination.name} from {COURSE_COMMIT[:7]}.')


if __name__ == '__main__':
    prepare()

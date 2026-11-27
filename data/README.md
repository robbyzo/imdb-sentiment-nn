# IMDb data

`python data/prepare.py` fetches `data/imdb_balanced_10k.csv` from the
[course repository](https://gitee.com/lundechen/data_engineering_master_2026_fall/blob/cf10d7b5c0ba417c76723e34de49d3512766748e/session-400/datasets/imdb_balanced_10k.csv)
and verifies its SHA-256. The course CSV contains 10,000 rows with columns
`text` and `label`, where `0` is negative and `1` is positive. The training
script assigns stratified data splits because the supplied CSV has no split
column.

GitHub Actions downloads the dataset during the build. The raw reviews are
available from the course repository.

# Datasets

Two public benchmarks are used. They are **not** redistributed here; fetch them
with `bash data/download.sh`, or download manually.

## NSL-KDD  ->  `data/`
Files required: `KDDTrain+.txt`, `KDDTest+.txt` (the official split).
Official page: https://www.unb.ca/cic/datasets/nsl.html

## UNSW-NB15  ->  `data_unsw/`
Files required: `train.csv`, `test.csv` (official training/testing sets, with
the `attack_cat` and `label` columns).
Official page: https://research.unsw.edu.au/projects/unsw-nb15-dataset

Required layout after download:
```
data/KDDTrain+.txt
data/KDDTest+.txt
data_unsw/train.csv
data_unsw/test.csv
```

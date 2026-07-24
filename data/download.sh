#!/usr/bin/env bash
# Fetch NSL-KDD (-> data/) and UNSW-NB15 (-> data_unsw/) from public mirrors.
# Official sources (use these if a mirror moves):
#   NSL-KDD:    https://www.unb.ca/cic/datasets/nsl.html
#   UNSW-NB15:  https://research.unsw.edu.au/projects/unsw-nb15-dataset
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data data_unsw
echo "Downloading NSL-KDD ..."
curl -fSL -o data/KDDTrain+.txt "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTrain%2B.txt"
curl -fSL -o data/KDDTest+.txt  "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTest%2B.txt"
echo "Downloading UNSW-NB15 ..."
curl -fSL -o data_unsw/train.csv "https://raw.githubusercontent.com/Nir-J/ML-Projects/master/UNSW-Network_Packet_Classification/UNSW_NB15_training-set.csv"
curl -fSL -o data_unsw/test.csv  "https://raw.githubusercontent.com/Nir-J/ML-Projects/master/UNSW-Network_Packet_Classification/UNSW_NB15_testing-set.csv"
echo "Done. Files:"; ls -la data/KDDTrain+.txt data/KDDTest+.txt data_unsw/train.csv data_unsw/test.csv

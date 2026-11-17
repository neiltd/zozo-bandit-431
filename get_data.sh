#!/bin/sh
# Downloads the ZOZO Open Bandit Dataset (413 MB zip) into data/raw/.
set -e
mkdir -p data/raw
cd data/raw
curl -L -o open_bandit_dataset.zip https://research.zozo.com/data_release/open_bandit_dataset.zip
unzip -q -o open_bandit_dataset.zip -d extracted
echo "Done. Files are in data/raw/extracted/"

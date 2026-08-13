#!/bin/bash
# Fetch the Credit Card Fraud Detection dataset from Kaggle into data/raw/.
set -euo pipefail

DATA_DIR="data/raw"
ZIP_FILE="$DATA_DIR/creditcardfraud.zip"
KAGGLE_URL="https://www.kaggle.com/api/v1/datasets/download/mlg-ulb/creditcardfraud"

if [ -f "$DATA_DIR/creditcard.csv" ]; then
    echo "Dataset already present at $DATA_DIR/creditcard.csv — nothing to do."
    exit 0
fi

mkdir -p "$DATA_DIR"

echo "Downloading the dataset from Kaggle..."
curl -fL -o "$ZIP_FILE" "$KAGGLE_URL"

echo "Extracting..."
unzip -o "$ZIP_FILE" -d "$DATA_DIR"
rm "$ZIP_FILE"

echo "Done — dataset available at $DATA_DIR/creditcard.csv"

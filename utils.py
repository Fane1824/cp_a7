import re
import math
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error

DATA_DIR = "."
OUTPUT_DIR = "./outputs"
OUTPUT_DIR_GPT2 = "./outputs_gpt2"

BNC_FILE = f"{DATA_DIR}/bnc.csv"
BROWN_TRAIN_FILE = f"{DATA_DIR}/srilm/browndata/brown-train.txt"
BROWN_DEV_FILE = f"{DATA_DIR}/srilm/browndata/brown-dev.txt"
BROWN_TEST_FILE = f"{DATA_DIR}/srilm/browndata/brown-test.txt"
ALL_BROWN_FILES = [BROWN_TRAIN_FILE, BROWN_DEV_FILE, BROWN_TEST_FILE]

SRILM_NGRAM = f"{DATA_DIR}/srilm/ngram"
SRILM_NGRAM_COUNT = f"{DATA_DIR}/srilm/ngram-count"

WORD_PATTERN = re.compile(r"[a-z]+(?:'[a-z]+)?")


def extract_words(text):
    return WORD_PATTERN.findall(str(text).lower())


def count_letters(word):
    return sum(1 for ch in word if ch.isalpha())


def read_bnc(filepath=None):
    filepath = filepath or BNC_FILE
    df = pd.read_csv(filepath, sep="\t")
    if "language" in df.columns:
        df = df[df["language"] == "en"]
    df = df.reset_index(drop=True)
    if "MOP" in df.columns:
        grouped = df.groupby("MOP")["mean_rating"]
        df["rating_z_by_mop"] = grouped.transform(lambda s: (s - s.mean()) / s.std())
    else:
        df["rating_z_by_mop"] = df["mean_rating"]
    return df


def fit_predictor(data, x_col, y_col="length"):
    X = data[[x_col]].values
    y = data[y_col].values
    reg = LinearRegression().fit(X, y)
    y_hat = reg.predict(X)
    return {
        "predictor": x_col,
        "r2": r2_score(y, y_hat),
        "rmse": np.sqrt(mean_squared_error(y, y_hat)),
        "coefficient": reg.coef_[0],
        "intercept": reg.intercept_,
    }


def read_lines_lower(path):
    with open(path, "r", encoding="utf-8", errors="ignore") as fh:
        return fh.read().lower().splitlines()


def gather_corpus_sentences():
    lines = []
    bnc = pd.read_csv(BNC_FILE, sep="\t")
    lines.extend(bnc["text"].astype(str).str.lower().tolist())
    for p in ALL_BROWN_FILES:
        lines.extend(read_lines_lower(p))
    result = []
    for line in lines:
        tokens = [w for w in extract_words(line) if count_letters(w) > 0]
        if tokens:
            result.append(tokens)
    return result

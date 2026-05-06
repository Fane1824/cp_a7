"""
Question 1 & 2: Train n-gram LMs on Brown corpus, score BNC sentences,
compute Spearman correlations with human acceptability ratings.
"""

import os
import re
import subprocess
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from utils import read_bnc, SRILM_NGRAM, SRILM_NGRAM_COUNT, BROWN_TRAIN_FILE, OUTPUT_DIR

os.makedirs(OUTPUT_DIR, exist_ok=True)

LOWERED_TRAIN = os.path.join(OUTPUT_DIR, "brown-train-lower.txt")
BNC_SENT_FILE = os.path.join(OUTPUT_DIR, "bnc-sentences-lower.txt")

LM_PATHS = {
    "trigram": os.path.join(OUTPUT_DIR, "brown-trigram-kn.lm"),
    "bigram": os.path.join(OUTPUT_DIR, "brown-bigram-kn.lm"),
    "unigram": os.path.join(OUTPUT_DIR, "brown-unigram.lm"),
}


def write_lowercased(src, dst):
    with open(src, encoding="utf-8", errors="ignore") as fin:
        content = fin.read().lower()
    with open(dst, "w", encoding="utf-8") as fout:
        fout.write(content)


def execute(cmd):
    print("$", " ".join(cmd))
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        print(proc.stdout)
        print(proc.stderr)
        raise RuntimeError(f"Command exited with code {proc.returncode}")
    return proc


def build_language_model(order, lm_out):
    execute([
        SRILM_NGRAM_COUNT,
        "-order", str(order),
        "-text", LOWERED_TRAIN,
        "-lm", lm_out,
        "-kndiscount", "-interpolate", "-unk",
    ])


def compute_sentence_scores(lm_path):
    proc = execute([
        SRILM_NGRAM,
        "-lm", lm_path,
        "-ppl", BNC_SENT_FILE,
        "-debug", "1", "-unk",
    ])
    pat = (
        r"1 sentences,\s+(\d+) words,\s+\d+ OOVs\s*\n"
        r"\d+ zeroprobs, logprob=\s+(-?[\d.]+(?:e[+-]?\d+)?)"
    )
    hits = re.findall(pat, proc.stdout)
    n_words = np.array([int(h[0]) for h in hits])
    logprobs = np.array([float(h[1]) for h in hits])
    return n_words, logprobs


def spearman_table(df, score_columns):
    records = []
    for col in score_columns:
        rho_raw, p_raw = spearmanr(df[col], df["mean_rating"])
        rho_z, p_z = spearmanr(df[col], df["rating_z_by_mop"])
        records.append({
            "score": col,
            "spearman_with_raw_mean_rating": rho_raw,
            "p_raw": p_raw,
            "spearman_with_mop_normalized_rating": rho_z,
            "p_normalized": p_z,
        })
    return pd.DataFrame(records)


def main():
    write_lowercased(BROWN_TRAIN_FILE, LOWERED_TRAIN)

    bnc = read_bnc()

    with open(BNC_SENT_FILE, "w", encoding="utf-8") as f:
        for s in bnc["text"].astype(str):
            f.write(s.lower().strip() + "\n")

    build_language_model(3, LM_PATHS["trigram"])
    build_language_model(2, LM_PATHS["bigram"])
    build_language_model(1, LM_PATHS["unigram"])

    scores = {}
    for name in ("trigram", "bigram", "unigram"):
        scores[name] = compute_sentence_scores(LM_PATHS[name])

    n_tri, lp_tri = scores["trigram"]
    n_bi, lp_bi = scores["bigram"]
    _n_uni, lp_uni = scores["unigram"]

    for arr in (lp_tri, lp_bi, lp_uni):
        assert len(arr) == len(bnc), "Score count mismatch with BNC rows"

    bnc["trigram_logprob"] = lp_tri
    bnc["trigram_avg_logprob"] = lp_tri / n_tri
    # SLOR: both raw (as defined in instructions) and length-normalized
    bnc["trigram_slor_raw"] = lp_tri - lp_uni
    bnc["trigram_slor"] = (lp_tri - lp_uni) / n_tri

    bnc["bigram_logprob"] = lp_bi
    bnc["bigram_avg_logprob"] = lp_bi / n_bi
    bnc["bigram_slor_raw"] = lp_bi - lp_uni
    bnc["bigram_slor"] = (lp_bi - lp_uni) / n_bi

    cols = [
        "trigram_logprob", "trigram_avg_logprob", "trigram_slor",
        "trigram_slor_raw",
        "bigram_logprob", "bigram_avg_logprob", "bigram_slor",
        "bigram_slor_raw",
    ]
    corr = spearman_table(bnc, cols)

    print("\nSpearman correlation results:")
    print(corr.to_string(index=False))

    corr.to_csv(os.path.join(OUTPUT_DIR, "q1_q2_spearman_results.csv"), index=False)
    bnc.to_csv(os.path.join(OUTPUT_DIR, "q1_q2_sentence_scores.csv"), index=False)


if __name__ == "__main__":
    main()

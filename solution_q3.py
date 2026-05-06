"""
Question 3: Combine BNC + Brown, analyse word length vs frequency
and information content, test the Piantadosi hypothesis.
"""

import os
import math
import collections
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import pearsonr

from utils import (
    extract_words, count_letters, gather_corpus_sentences, fit_predictor, OUTPUT_DIR,
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

SMOOTHING_ALPHA = 0.1


def build_word_table(sentences):
    flat = [w for sent in sentences for w in sent]
    freq = collections.Counter(flat)
    total = len(flat)
    records = []
    for w, cnt in freq.items():
        records.append({
            "word": w,
            "length": count_letters(w),
            "frequency": cnt,
            "log10_frequency": math.log10(cnt),
            "unigram_information": -math.log2(cnt / total),
        })
    return pd.DataFrame(records), freq, total


def estimate_contextual_surprisal(sentences, vocab_size):
    bigram_ctx = collections.Counter()
    trigram_ctx = collections.Counter()

    for tokens in sentences:
        extended = ["<s>", "<s>"] + tokens
        for pos in range(2, len(extended)):
            ctx = (extended[pos - 2], extended[pos - 1])
            bigram_ctx[ctx] += 1
            trigram_ctx[(ctx, extended[pos])] += 1

    acc = collections.defaultdict(float)
    occ = collections.Counter()

    for tokens in sentences:
        extended = ["<s>", "<s>"] + tokens
        for pos in range(2, len(extended)):
            ctx = (extended[pos - 2], extended[pos - 1])
            tok = extended[pos]
            p = (trigram_ctx[(ctx, tok)] + SMOOTHING_ALPHA) / (
                bigram_ctx[ctx] + SMOOTHING_ALPHA * vocab_size
            )
            acc[tok] += -math.log2(p)
            occ[tok] += 1

    return acc, occ


def save_plot(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def main():
    sentences = gather_corpus_sentences()
    word_df, freq, total = build_word_table(sentences)
    vocab_size = len(freq)

    print(f"Corpus: {total:,} tokens, {vocab_size:,} types")

    surp_sum, surp_n = estimate_contextual_surprisal(sentences, vocab_size)
    word_df["information_content"] = word_df["word"].map(
        lambda w: surp_sum[w] / surp_n[w]
    )
    word_df.to_csv(os.path.join(OUTPUT_DIR, "q3_word_statistics.csv"), index=False)

    # Histogram
    by_len = word_df.groupby("length").size().reset_index(name="num_words")
    by_len.to_csv(os.path.join(OUTPUT_DIR, "q3_length_counts.csv"), index=False)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(by_len["length"], by_len["num_words"])
    ax.set_xlabel("Word length in letters")
    ax.set_ylabel("Number of word types")
    ax.set_title("Histogram of word lengths")
    save_plot(fig, os.path.join(OUTPUT_DIR, "q3_histogram_word_lengths.png"))

    # Regressions
    reg_df = pd.DataFrame([
        fit_predictor(word_df, "log10_frequency"),
        fit_predictor(word_df, "information_content"),
    ])
    print("\nRegression results:\n", reg_df.to_string(index=False))
    reg_df.to_csv(os.path.join(OUTPUT_DIR, "q3_regression_results.csv"), index=False)

    # Shortest words
    shortest_len = word_df["length"].min()
    shortest = (
        word_df[word_df["length"] == shortest_len]
        .sort_values("frequency", ascending=False)
    )
    print(f"\nShortest words (length={shortest_len}):\n",
          shortest.head(30).to_string(index=False))
    shortest.to_csv(os.path.join(OUTPUT_DIR, "q3_shortest_words.csv"), index=False)

    # Pearson
    r_val, p_val = pearsonr(word_df["length"], word_df["frequency"])
    print(f"\nPearson r(length, frequency) = {r_val:.6f}, p = {p_val:.2e}")
    with open(os.path.join(OUTPUT_DIR, "q3_pearson_length_frequency.txt"), "w") as fh:
        fh.write(f"Pearson r between word length and frequency = {r_val}\n")
        fh.write(f"p-value = {p_val}\n")

    # Scatter: length vs frequency
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(word_df["length"], word_df["frequency"], alpha=0.3)
    ax.set_xlabel("Word length")
    ax.set_ylabel("Frequency")
    ax.set_title("Word length vs frequency")
    save_plot(fig, os.path.join(OUTPUT_DIR, "q3_length_vs_frequency.png"))

    # Scatter: log-log
    word_df["log10_length"] = np.log10(word_df["length"])
    word_df["log10_frequency"] = np.log10(word_df["frequency"])

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(word_df["log10_length"], word_df["log10_frequency"], alpha=0.3)
    ax.set_xlabel("log10(word length)")
    ax.set_ylabel("log10(frequency)")
    ax.set_title("log10(word length) vs log10(frequency)")
    save_plot(fig, os.path.join(OUTPUT_DIR, "q3_log_length_vs_log_frequency.png"))

    # Scatter: log-length vs IC
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(word_df["log10_length"], word_df["information_content"], alpha=0.3)
    ax.set_xlabel("log10(word length)")
    ax.set_ylabel("Information content")
    ax.set_title("log10(word length) vs information content")
    save_plot(fig, os.path.join(OUTPUT_DIR, "q3_log_length_vs_information_content.png"))

    print("\nAll Q3 outputs saved to", OUTPUT_DIR)


if __name__ == "__main__":
    main()

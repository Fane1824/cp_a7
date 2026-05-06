"""
Extra Credit: Repeat Q1/Q2 and Q3 using GPT-2 small as the language model
instead of SRILM n-grams.
"""

import os
import math
import collections
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tqdm import tqdm
from scipy.stats import spearmanr, pearsonr
from transformers import GPT2TokenizerFast, GPT2LMHeadModel

from utils import (
    extract_words, count_letters, read_bnc,
    BNC_FILE, ALL_BROWN_FILES, BROWN_TRAIN_FILE,
    fit_predictor, OUTPUT_DIR_GPT2, read_lines_lower,
)

os.makedirs(OUTPUT_DIR_GPT2, exist_ok=True)

MODEL_ID = "gpt2"
CTX_LIMIT = 900
SENTENCE_CAP = None
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print(f"Device: {DEVICE}")

# ── Load model ──────────────────────────────────────────────

tok = GPT2TokenizerFast.from_pretrained(MODEL_ID)
lm = GPT2LMHeadModel.from_pretrained(MODEL_ID)
tok.pad_token = tok.eos_token
lm.to(DEVICE).eval()

BOS_ID = torch.tensor([[tok.eos_token_id]], device=DEVICE)


# ── Unigram baseline from Brown training set ────────────────

def brown_unigram_model():
    ctr = collections.Counter()
    with open(BROWN_TRAIN_FILE, encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            ctr.update(extract_words(line))
    n = sum(ctr.values())
    return ctr, n, len(ctr)


def unigram_score(text, ctr, n, v, alpha=0.1):
    words = extract_words(text)
    if not words:
        return 0.0, 0
    lp = sum(math.log((ctr[w] + alpha) / (n + alpha * v)) for w in words)
    return lp, len(words)


# ── GPT-2 scoring helpers ───────────────────────────────────

@torch.no_grad()
def sentence_logprob(text):
    text = str(text).strip().lower()
    if not text:
        return 0.0, 0
    enc = tok(text, return_tensors="pt", truncation=True,
              max_length=CTX_LIMIT, add_special_tokens=False)
    ids = torch.cat([BOS_ID, enc["input_ids"].to(DEVICE)], dim=1)
    logits = lm(ids).logits
    lps = torch.nn.functional.log_softmax(logits[:, :-1, :], dim=-1)
    per_token = lps.gather(-1, ids[:, 1:].unsqueeze(-1)).squeeze(-1)
    return per_token.sum().item(), ids.shape[1] - 1


@torch.no_grad()
def word_surprisals(words):
    if not words:
        return []
    enc = tok(words, is_split_into_words=True, return_tensors="pt",
              truncation=True, max_length=CTX_LIMIT, add_special_tokens=False)
    wids = enc.word_ids(0)
    ids = enc["input_ids"].to(DEVICE)
    if ids.shape[1] == 0:
        return []
    full_ids = torch.cat([BOS_ID, ids], dim=1)
    full_wids = [None] + wids
    logits = lm(full_ids).logits
    lps = torch.nn.functional.log_softmax(logits[:, :-1, :], dim=-1)
    per_tok = lps.gather(-1, full_ids[:, 1:].unsqueeze(-1)).squeeze(0).squeeze(-1)

    bucket = collections.defaultdict(float)
    for k, val in enumerate(per_tok):
        w = full_wids[k + 1]
        if w is not None and w < len(words):
            bucket[w] += -val.item()

    return [(words[i], bucket[i]) for i in range(len(words)) if i in bucket]


# ── Q1 + Q2 ─────────────────────────────────────────────────

def run_sentence_scoring():
    print("\n── Q1/Q2: GPT-2 sentence scoring ──")
    bnc = read_bnc()
    uni_ctr, uni_n, uni_v = brown_unigram_model()

    gpt_lps, gpt_toks, uni_lps, wcounts = [], [], [], []
    for sent in tqdm(bnc["text"].astype(str), desc="GPT-2 scoring"):
        g_lp, g_tc = sentence_logprob(sent)
        u_lp, wc = unigram_score(sent, uni_ctr, uni_n, uni_v)
        gpt_lps.append(g_lp)
        gpt_toks.append(g_tc)
        uni_lps.append(u_lp)
        wcounts.append(max(wc, 1))

    gpt_arr = np.array(gpt_lps)
    uni_arr = np.array(uni_lps)
    wc_arr = np.array(wcounts)

    bnc["gpt2_logprob"] = gpt_arr
    bnc["gpt2_avg_logprob_per_word"] = gpt_arr / wc_arr
    bnc["gpt2_slor"] = (gpt_arr - uni_arr) / wc_arr

    metrics = ["gpt2_logprob", "gpt2_avg_logprob_per_word", "gpt2_slor"]
    rows = []
    for m in metrics:
        rho_r, p_r = spearmanr(bnc[m], bnc["mean_rating"])
        rho_z, p_z = spearmanr(bnc[m], bnc["rating_z_by_mop"])
        rows.append({"score": m,
                      "spearman_with_raw_mean_rating": rho_r, "p_raw": p_r,
                      "spearman_with_mop_normalized_rating": rho_z, "p_normalized": p_z})
    corr = pd.DataFrame(rows)
    print("\n", corr.to_string(index=False))

    bnc.to_csv(os.path.join(OUTPUT_DIR_GPT2, "extra_q1_q2_gpt2_sentence_scores.csv"), index=False)
    corr.to_csv(os.path.join(OUTPUT_DIR_GPT2, "extra_q1_q2_gpt2_spearman_results.csv"), index=False)
    return bnc, corr


# ── Q3 ───────────────────────────────────────────────────────

def load_sentences():
    lines = []
    bnc = pd.read_csv(BNC_FILE, sep="\t")
    lines.extend(bnc["text"].astype(str).str.lower().tolist())
    for p in ALL_BROWN_FILES:
        lines.extend(read_lines_lower(p))
    out = []
    for line in lines:
        ws = [w for w in extract_words(line) if count_letters(w) > 0]
        if ws:
            out.append(ws)
    return out[:SENTENCE_CAP] if SENTENCE_CAP else out


def save_fig(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def run_word_analysis():
    print("\n── Q3: GPT-2 word-level IC ──")
    sents = load_sentences()
    print(f"Sentences: {len(sents)}")

    freq = collections.Counter()
    ic_sum = collections.defaultdict(float)
    ic_n = collections.Counter()

    for ws in tqdm(sents, desc="GPT-2 word surprisals"):
        freq.update(ws)
        for w, s in word_surprisals(ws):
            ic_sum[w] += s
            ic_n[w] += 1

    records = []
    for w, cnt in freq.items():
        if ic_n[w] == 0:
            continue
        records.append({
            "word": w,
            "length": count_letters(w),
            "frequency": cnt,
            "log10_frequency": math.log10(cnt),
            "information_content_gpt2": ic_sum[w] / ic_n[w],
        })
    wdf = pd.DataFrame(records)
    wdf.to_csv(os.path.join(OUTPUT_DIR_GPT2, "extra_q3_gpt2_word_statistics.csv"), index=False)
    print(f"Vocab after scoring: {len(wdf)}")

    # histogram
    lc = wdf.groupby("length").size().reset_index(name="num_words")
    lc.to_csv(os.path.join(OUTPUT_DIR_GPT2, "extra_q3_gpt2_length_counts.csv"), index=False)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(lc["length"], lc["num_words"])
    ax.set(xlabel="Word length in letters", ylabel="Number of word types",
           title="Histogram of word lengths")
    save_fig(fig, os.path.join(OUTPUT_DIR_GPT2, "extra_q3_gpt2_histogram_word_lengths.png"))

    # regressions
    reg = pd.DataFrame([
        fit_predictor(wdf, "log10_frequency"),
        fit_predictor(wdf, "information_content_gpt2"),
    ])
    print("\nRegression:\n", reg.to_string(index=False))
    reg.to_csv(os.path.join(OUTPUT_DIR_GPT2, "extra_q3_gpt2_regression_results.csv"), index=False)

    # shortest words
    mn = wdf["length"].min()
    short = wdf[wdf["length"] == mn].sort_values("frequency", ascending=False)
    short.to_csv(os.path.join(OUTPUT_DIR_GPT2, "extra_q3_gpt2_shortest_words.csv"), index=False)

    # pearson
    r, p = pearsonr(wdf["length"], wdf["frequency"])
    with open(os.path.join(OUTPUT_DIR_GPT2, "extra_q3_gpt2_pearson_length_frequency.txt"), "w") as f:
        f.write(f"Pearson r between word length and frequency = {r}\n")
        f.write(f"p-value = {p}\n")

    # plots
    wdf["log10_length"] = np.log10(wdf["length"])

    for xc, yc, xl, yl, title, fname in [
        ("length", "frequency", "Word length", "Frequency",
         "Word length vs frequency", "extra_q3_gpt2_length_vs_frequency.png"),
        ("log10_length", "log10_frequency", "log10(word length)", "log10(frequency)",
         "log10(word length) vs log10(frequency)", "extra_q3_gpt2_log_length_vs_log_frequency.png"),
        ("log10_length", "information_content_gpt2", "log10(word length)", "GPT-2 information content",
         "log10(word length) vs GPT-2 information content", "extra_q3_gpt2_log_length_vs_information_content.png"),
    ]:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.scatter(wdf[xc], wdf[yc], alpha=0.3)
        ax.set(xlabel=xl, ylabel=yl, title=title)
        save_fig(fig, os.path.join(OUTPUT_DIR_GPT2, fname))

    print("\nAll GPT-2 Q3 outputs saved to", OUTPUT_DIR_GPT2)
    return wdf, reg


if __name__ == "__main__":
    run_sentence_scoring()
    run_word_analysis()

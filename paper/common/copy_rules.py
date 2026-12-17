import numpy as np


def top_frequent_tokens(tokens, top_k=500, vocab_size=50257):
    counts = np.bincount(np.asarray(tokens, dtype=np.int64), minlength=vocab_size)
    return set(np.argsort(-counts)[:top_k].tolist())


def copy_position_pairs(window_tokens, excluded_tokens, ngram=3, min_gap=64, min_pos=128):
    seq = [int(t) for t in window_tokens]
    seen = {}
    pairs = []
    for j in range(ngram - 1, len(seq)):
        key = tuple(seq[j - ngram + 1 : j + 1])
        if j >= min_pos and key in seen and seen[key] <= j - min_gap and seq[j] not in excluded_tokens:
            pairs.append((j - 1, seen[key]))
        seen.setdefault(key, j)
    return pairs


def copy_and_other_masks(window_tokens, excluded_tokens, ngram=3, min_gap=64, min_pos=128):
    length = len(window_tokens) - 1
    copy_mask = np.zeros(length, dtype=bool)
    for pred_pos, _ in copy_position_pairs(window_tokens, excluded_tokens, ngram, min_gap, min_pos):
        copy_mask[pred_pos] = True
    other_mask = (np.arange(length) >= (min_pos - 1)) & (~copy_mask)
    return copy_mask, other_mask


def compute_did(nll_cwcb_copy, nll_base_copy, nll_cwcb_other, nll_base_other):
    diff_copy = float(nll_cwcb_copy) - float(nll_base_copy)
    diff_other = float(nll_cwcb_other) - float(nll_base_other)
    return {"copy_diff": diff_copy, "other_diff": diff_other, "did": diff_copy - diff_other}

import itertools
import math
import numpy as np


def exact_sign_flip(diffs, alternative="greater"):
    arr = np.asarray(diffs, dtype=np.float64)
    n = len(arr)
    observed = float(arr.mean())
    signs = np.array(list(itertools.product((-1.0, 1.0), repeat=n)), dtype=np.float64)
    perm_means = (signs * arr[None, :]).mean(axis=1)

    if alternative == "greater":
        p_val = float(np.mean(perm_means >= observed - 1e-15))
    elif alternative == "less":
        p_val = float(np.mean(perm_means <= observed + 1e-15))
    else:
        p_val = float(np.mean(np.abs(perm_means) >= abs(observed) - 1e-15))

    return {
        "n": n,
        "mean": observed,
        "sd": float(arr.std(ddof=1)) if n > 1 else 0.0,
        "wins": int(np.sum(arr > 0)) if alternative == "greater" else int(np.sum(arr < 0)),
        "p_sign_flip": p_val,
    }


def exact_wilcoxon(diffs, alternative="greater"):
    arr = np.asarray(diffs, dtype=np.float64)
    nonzero = arr[arr != 0.0]
    m = len(nonzero)
    if m == 0:
        return 1.0

    abs_vals = np.abs(nonzero)
    order = np.argsort(abs_vals)
    ranks = np.empty(m, dtype=np.float64)
    idx = 0
    while idx < m:
        end = idx + 1
        while end < m and abs_vals[order[end]] == abs_vals[order[idx]]:
            end += 1
        avg_rank = 0.5 * (idx + 1 + end)
        ranks[order[idx:end]] = avg_rank
        idx = end

    observed = (
        float(ranks[nonzero > 0].sum()) if alternative == "greater" else float(ranks[nonzero < 0].sum())
    )
    signs = np.array(list(itertools.product((0.0, 1.0), repeat=m)), dtype=np.float64)
    dist = (signs * ranks[None, :]).sum(axis=1)
    return float(np.mean(dist >= observed - 1e-12))


def holm_correction(p_values):
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * p_values[idx])
        running_max = max(running_max, val)
        adjusted[idx] = running_max
    return adjusted


def tost_equivalence(diffs, margin=0.02):
    arr = np.asarray(diffs, dtype=np.float64)
    p_upper = exact_sign_flip(arr + margin, alternative="greater")["p_sign_flip"]
    p_lower = exact_sign_flip(margin - arr, alternative="greater")["p_sign_flip"]
    return {"margin": margin, "p_tost": max(p_upper, p_lower), "mean": float(arr.mean())}


def paired_t_ci95(diffs):
    arr = np.asarray(diffs, dtype=np.float64)
    n = len(arr)
    mean = float(arr.mean())
    if n <= 1:
        return [mean, mean]
    se = float(arr.std(ddof=1)) / math.sqrt(n)
    t_table = {9: 2.262157, 19: 2.093024, 29: 2.045230}
    crit = t_table.get(n - 1, 1.959964)
    return [mean - crit * se, mean + crit * se]


def paired_bootstrap(diffs, resamples=10000, seed=0, alternative="less"):
    arr = np.asarray(diffs, dtype=np.float64)
    rng = np.random.default_rng(seed)
    indices = rng.integers(len(arr), size=(resamples, len(arr)))
    boot = arr[indices].mean(axis=1)
    mean = float(arr.mean())
    ci95 = np.quantile(boot, [0.025, 0.975]).tolist()

    centered = boot - mean
    if alternative == "less":
        p_val = float((1 + np.sum(centered <= mean)) / (resamples + 1))
    else:
        p_val = float((1 + np.sum(centered >= mean)) / (resamples + 1))

    return {
        "n": int(len(arr)),
        "mean": mean,
        "ci95": ci95,
        "p_one_sided": p_val,
        "wins": int(np.sum(arr < 0)) if alternative == "less" else int(np.sum(arr > 0)),
    }

import argparse
import json
from pathlib import Path
import sys
import numpy as np
import torch
from torch.nn import functional as F

PAPER_DIR = Path(__file__).resolve().parents[1]
if str(PAPER_DIR) not in sys.path:
    sys.path.insert(0, str(PAPER_DIR))

from common.data import cosine_lr_scale, use_bf16
from common.gdn import build_gdn_model
from train_patched_mqar import mqar_optimizer

VOCAB_SIZE = 8192
TRAIN_MIXTURE = ((64, 4, 100_000), (128, 8, 20_000), (256, 16, 20_000), (256, 32, 20_000), (256, 64, 20_000))
TEST_SETTINGS = (
    (64, 4, 1000),
    (64, 8, 1000),
    (64, 16, 1000),
    (128, 32, 1000),
    (256, 64, 1000),
    (512, 64, 1000),
    (512, 128, 1000),
    (1024, 256, 1000),
)


def sample_zoology_mqar(count, seq_len, num_pairs, seed, power_a=0.01):
    rng = np.random.default_rng(seed)
    context = 2 * num_pairs
    half = VOCAB_SIZE // 2

    def draw_distinct(low, high):
        chunks = []
        for offset in range(0, count, 4096):
            noise = rng.random((min(4096, count - offset), high - low))
            chunks.append(np.argpartition(noise, num_pairs - 1, axis=1)[:, :num_pairs])
        return rng.permuted(np.concatenate(chunks), axis=1) + low

    keys = draw_distinct(1, half)
    values = draw_distinct(half, VOCAB_SIZE)
    kvs = np.zeros((count, context), dtype=np.int64)
    kvs[:, 0::2] = keys
    kvs[:, 1::2] = values

    space = (seq_len - context) // 2
    weights = power_a * np.arange(1, space + 1) ** (power_a - 1.0)
    weights /= weights.sum()
    race = np.log(rng.random((count, space))) / weights
    gaps = np.argsort(-race, axis=1)[:, :num_pairs]

    queries = np.zeros((count, seq_len - context + 1), dtype=np.int64)
    np.put_along_axis(queries, 2 * gaps, keys, axis=1)
    seq = np.concatenate([kvs, queries], axis=1)[:, :-1]
    labels = np.full((count, seq_len + 1), -100, dtype=np.int64)
    np.put_along_axis(labels, 2 * gaps + context + 1, values, axis=1)
    filler = rng.integers(VOCAB_SIZE, size=seq.shape)
    return np.where(seq == 0, filler, seq), labels[:, 1:]


def make_sets(settings, seed):
    return [
        (length, pairs, *sample_zoology_mqar(n, length, pairs, seed + i))
        for i, (length, pairs, n) in enumerate(settings)
    ]


def train_and_eval_zoology(variant, seed, epochs=16, batch_size=128, lr=3e-3, device="cuda"):
    model = build_gdn_model(variant, vocab=VOCAB_SIZE, width=64, heads=4, layers=2, ffn=128, seed=seed).to(
        device
    )
    train_sets = make_sets(TRAIN_MIXTURE, 0)
    test_sets = make_sets(TEST_SETTINGS, 1_000_003)
    batches = [(i, s) for i, (_, _, x, _) in enumerate(train_sets) for s in range(0, len(x), batch_size)]
    total = epochs * len(batches)
    warmup = max(1, total // 50)
    optimizer = mqar_optimizer(model, lr)
    bf16 = use_bf16(device)

    step = 0
    for epoch in range(epochs):
        model.train()
        for j in np.random.default_rng(seed * 1000 + epoch).permutation(len(batches)):
            i, start = batches[j]
            _, _, xs, ys = train_sets[i]
            step += 1
            for group in optimizer.param_groups:
                group["lr"] = lr * cosine_lr_scale(step, total, warmup)
            bx = torch.from_numpy(xs[start : start + batch_size]).to(device)
            by = torch.from_numpy(ys[start : start + batch_size]).to(device)
            with torch.autocast(torch.device(device).type, dtype=torch.bfloat16, enabled=bf16):
                logits = model(bx)
            loss = F.cross_entropy(logits.float().flatten(0, 1), by.flatten(), ignore_index=-100)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

    model.eval()
    per_setting = {}
    with torch.no_grad():
        for length, pairs, tx, ty in test_sets:
            correct = 0
            total_labels = 0
            for offset in range(0, len(tx), 64):
                bx = torch.from_numpy(tx[offset : offset + 64]).to(device)
                by = torch.from_numpy(ty[offset : offset + 64]).to(device)
                with torch.autocast(torch.device(device).type, dtype=torch.bfloat16, enabled=bf16):
                    preds = model(bx).argmax(dim=-1)
                mask = by != -100
                correct += int((preds[mask] == by[mask]).sum())
                total_labels += int(mask.sum())
            per_setting[f"L{length}_KV{pairs}"] = correct / total_labels

    mean_acc = sum(per_setting.values()) / len(per_setting)
    return {"mean_accuracy": mean_acc, "per_setting": per_setting}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["gdn", "gdn_cwcb"])
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/zoology_mqar"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary = {}
    for variant in args.models:
        rows = []
        for seed in args.seeds:
            res = train_and_eval_zoology(variant, seed=seed, epochs=args.epochs, device=args.device)
            rows.append({"seed": seed, **res})
            print(f"{variant} seed={seed} mean_acc={res['mean_accuracy']:.4f}", flush=True)
        mean = sum(r["mean_accuracy"] for r in rows) / len(rows)
        summary[variant] = {"mean_accuracy": mean, "per_seed": rows}

    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

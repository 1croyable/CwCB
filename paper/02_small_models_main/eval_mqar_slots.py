import argparse
import json
from pathlib import Path
import sys
import numpy as np
import torch

PAPER_DIR = Path(__file__).resolve().parents[1]
for path in (str(PAPER_DIR), str(PAPER_DIR / "03_write_rank_comparisons")):
    if path not in sys.path:
        sys.path.insert(0, path)

from common.stats import exact_sign_flip
from mechanisms import build_arm_patched
from train_patched_mqar import NUM_PAIRS, predict_patched, sample_patched_mqar


def evaluate_slots(model, packs=4, eval_seed=99_000_004, device="cuda"):
    test_x, test_y, orders = sample_patched_mqar(2000, packs, eval_seed)
    correct = predict_patched(model, test_x, packs, device) == test_y
    by_pair = np.zeros_like(correct)
    np.put_along_axis(by_pair, orders, correct, axis=1)
    per_slot = by_pair.reshape(len(test_x), NUM_PAIRS // packs, packs)
    n_p = per_slot.sum(axis=-1)
    slot_acc = [float(per_slot[..., s].mean()) for s in range(packs)]
    return {
        "accuracy": float(correct.mean()),
        "np_distribution": {str(k): float(np.mean(n_p == k)) for k in range(packs + 1)},
        "np_ge_2": float(np.mean(n_p >= 2)),
        "np_ge_3": float(np.mean(n_p >= 3)),
        "slot_accuracy": slot_acc,
        "slots_above_075": sum(acc > 0.75 for acc in slot_acc),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    parser.add_argument("--output", type=Path, default=Path("outputs/mqar_slots.json"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    results = {}
    for arm in ("gdn", "gdn_cwcb"):
        rows = []
        for seed in args.seeds:
            model = build_arm_patched(arm, seed).to(args.device)
            path = args.checkpoint_dir / arm / f"m4_s{seed}.pt"
            model.load_state_dict(torch.load(path, map_location=args.device, weights_only=True))
            metrics = evaluate_slots(model, device=args.device)
            rows.append({"seed": seed, **metrics})
            print(
                f"{arm} seed={seed} acc={metrics['accuracy']:.3f} Np>=2={metrics['np_ge_2']:.3f}", flush=True
            )
        dist = {str(k): float(np.mean([r["np_distribution"][str(k)] for r in rows])) for k in range(5)}
        results[arm] = {
            "mean_accuracy": float(np.mean([r["accuracy"] for r in rows])),
            "mean_np_ge_2": float(np.mean([r["np_ge_2"] for r in rows])),
            "mean_np_ge_3": float(np.mean([r["np_ge_3"] for r in rows])),
            "mean_np_distribution": dist,
            "per_seed": rows,
        }

    pairs = zip(results["gdn_cwcb"]["per_seed"], results["gdn"]["per_seed"])
    results["test_np_ge_2"] = exact_sign_flip(
        [a["np_ge_2"] - b["np_ge_2"] for a, b in pairs], alternative="greater"
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

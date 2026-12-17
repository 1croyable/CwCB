import argparse
import json
from pathlib import Path
import sys
import torch

PAPER_DIR = Path(__file__).resolve().parents[1]
for path in (str(PAPER_DIR), str(PAPER_DIR / "02_small_models_main")):
    if path not in sys.path:
        sys.path.insert(0, path)

from common.stats import exact_sign_flip, exact_wilcoxon
from eval_write_rank import measure_gdn_layer_ranks, measure_retnet_layer_ranks
from train_patched_mqar import PatchedMQARModel, sample_patched_mqar, train_and_eval_patched


def eval_ranks(model, backbone, device):
    model.eval()
    test_x, _, _ = sample_patched_mqar(32, packs=4, seed=777_777)
    slot_ids = torch.from_numpy(test_x).to(device)
    with torch.no_grad():
        x = model.patch_in(model.lm.token_embedding(slot_ids).flatten(-2))
        layers = []
        for block in model.lm.blocks:
            normed = block.norm(x)
            if backbone == "retnet":
                nr, er = measure_retnet_layer_ranks(block.mixer, normed, num_steps=8)
            else:
                nr, er = measure_gdn_layer_ranks(block.mixer, normed, num_steps=8)
            layers.append({"numerical_rank": nr, "energy_entropy_rank": er})
            x = block(x)
    return layers


def run_pair(backbone, rank, seeds, eval_seed, device, save_dir=None, epochs=16, train_samples=100_000):
    per_var = "gdn_cwcb" if backbone == "gdn" else "retnet_ucwcb"
    shared_var = "gdn_cwcb_shared" if backbone == "gdn" else "retnet_ucwcb_shared"

    rows = []
    for seed in seeds:
        entry = {"seed": seed}
        for tag, variant in (("shared", shared_var), ("cwcb", per_var)):
            model = PatchedMQARModel(variant, heads=1, head_v_dim=64, packs=4, seed=seed, rank=rank)
            res = train_and_eval_patched(
                model,
                packs=4,
                seed=seed,
                eval_seed=eval_seed,
                train_samples=train_samples,
                epochs=epochs,
                device=device,
            )
            entry[tag] = res["accuracy"]
            entry[f"{tag}_ranks"] = eval_ranks(model, backbone, device)
            if save_dir is not None:
                ckpt_dir = save_dir / variant
                ckpt_dir.mkdir(parents=True, exist_ok=True)
                torch.save(model.state_dict(), ckpt_dir / f"r{rank}_s{seed}.pt")
        entry["difference"] = entry["cwcb"] - entry["shared"]
        rows.append(entry)
        print(
            f"{backbone} r={rank} seed={seed} cwcb={entry['cwcb']:.4f} shared={entry['shared']:.4f}",
            flush=True,
        )

    diffs = [r["difference"] for r in rows]
    stats = exact_sign_flip(diffs, alternative="greater")
    stats["p_wilcoxon"] = exact_wilcoxon(diffs, alternative="greater")
    stats["mean_cwcb"] = sum(r["cwcb"] for r in rows) / len(rows)
    stats["mean_shared"] = sum(r["shared"] for r in rows) / len(rows)
    stats["per_seed"] = rows
    return stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("select", "confirm_retnet", "confirm_gdn"), default="confirm_gdn")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/r32_confirm"))
    parser.add_argument("--save-checkpoints", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    save_dir = args.output_dir / "checkpoints" if args.save_checkpoints else None

    if args.mode == "select":
        seeds = list(range(40, 50))
        options = dict(epochs=8, train_samples=50_000)
        report = {
            f"r{r}": run_pair("retnet", r, seeds, 87_000_000, args.device, save_dir, **options)
            for r in (8, 32, 64)
        }
    elif args.mode == "confirm_retnet":
        report = run_pair("retnet", 32, list(range(60, 70)), 88_000_632, args.device, save_dir)
    else:
        report = run_pair("gdn", 32, list(range(70, 80)), 88_000_732, args.device, save_dir)

    (args.output_dir / f"{args.mode}.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

import argparse
import json
from pathlib import Path
import sys
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

PAPER_DIR = Path(__file__).resolve().parents[1]
for path in (str(PAPER_DIR.parent), str(PAPER_DIR), str(PAPER_DIR / "02_small_models_main")):
    if path not in sys.path:
        sys.path.insert(0, path)

from cwcb import circular_bind
from common.data import PackedTokenSplit, evaluate_wikitext_lm, train_wikitext_lm
from common.gdn import GatedDeltaNet, LanguageModel, ShortConvolution, build_gdn_model, split_heads
from common.scans import chunk_gated_delta, per_channel_gated_delta
from common.stats import exact_sign_flip, holm_correction, paired_t_ci95
from train_patched_mqar import PatchedMQARModel, train_and_eval_patched


class TriadicMixer(GatedDeltaNet):

    def __init__(self, d_model, heads, *, use_cwcb=False, head_k_dim=64, rank=8, slices=4):
        super().__init__(
            d_model, heads, variant="gdn_cwcb" if use_cwcb else "gdn", head_k_dim=head_k_dim, rank=rank
        )
        self.slices = slices
        self.kp_proj = nn.Linear(d_model, heads * slices, bias=False)
        self.qp_proj = nn.Linear(d_model, heads * slices, bias=False)
        self.kp_conv = ShortConvolution(heads * slices)
        self.qp_conv = ShortConvolution(heads * slices)

    def reset_binding_projections(self):
        super().reset_binding_projections()
        with torch.no_grad():
            std = self.kp_proj.in_features**-0.5
            self.kp_proj.weight.normal_(std=std)
            self.qp_proj.weight.normal_(std=std)

    def forward(self, x):
        heads = self.heads
        q = self.q_conv(self.q_proj(x))
        k = self.k_conv(self.k_proj(x))
        v = F.silu(self.v_conv(self.v_proj(x)))
        kp = self.kp_conv(self.kp_proj(x))
        qp = self.qp_conv(self.qp_proj(x))
        gate = self.g_proj(x)

        with torch.autocast(x.device.type, enabled=False):
            beta = self.b_proj(x).float().sigmoid().transpose(1, 2)
            g = (
                -self.A_log.float().exp() * F.softplus(self.a_proj(x).float() + self.dt_bias.float())
            ).transpose(1, 2)
            q = F.normalize(F.silu(split_heads(q.float(), heads)), dim=-1, eps=1e-6)
            k = F.normalize(F.silu(split_heads(k.float(), heads)), dim=-1, eps=1e-6)
            v = split_heads(v.float(), heads)
            kp = F.normalize(F.softplus(split_heads(kp.float(), heads)), dim=-1, eps=1e-6)
            qp = F.normalize(F.softplus(split_heads(qp.float(), heads)), dim=-1, eps=1e-6)
            scale = self.head_k_dim**-0.5

            if not self.uses_binding:
                joint_k = (k[..., :, None] * kp[..., None, :]).flatten(-2)
                joint_q = (q[..., :, None] * qp[..., None, :]).flatten(-2) * scale
                out, _ = chunk_gated_delta(joint_q, joint_k, v, g, beta)
            else:
                qz = split_heads(self.qz_proj(x).float(), heads)
                kz = split_heads(self.kz_proj(x).float(), heads)
                code = self.code.float()

                def run_memory(k_in, q_in, kz_in, qz_in, kp_in, qp_in, v_in, g_in, beta_in):
                    wk = circular_bind(k_in, kz_in, code, normalize=True, backend="torch")
                    rq = circular_bind(q_in, qz_in, code, normalize=True, backend="torch") * scale
                    joint_w = (wk[..., :, None] * kp_in[..., None, None, :]).flatten(-2)
                    joint_r = (rq[..., :, None] * qp_in[..., None, None, :]).flatten(-2)
                    return per_channel_gated_delta(joint_w, joint_r, v_in, g_in, beta_in, mode=self.scan_mode)

                if self.training and torch.is_grad_enabled():
                    out = checkpoint(run_memory, k, q, kz, qz, kp, qp, v, g, beta, use_reentrant=False)
                else:
                    out = run_memory(k, q, kz, qz, kp, qp, v, g, beta)

            out = self.o_norm(out, split_heads(gate.float(), heads))

        return self.o_proj(out.transpose(1, 2).flatten(-2).to(x.dtype))

    def state_elements(self):
        conv = 2 * self.q_conv.conv.in_channels + self.v_conv.conv.in_channels + 2 * self.heads * self.slices
        return self.heads * self.head_v_dim * self.head_k_dim * self.slices + conv * 3


def build_triadic_lm(name, seed, vocab_size=50257, slices=4):
    if name in ("gdn", "gdn_cwcb"):
        return build_gdn_model(name, vocab=vocab_size, width=64, heads=4, layers=3, ffn=96, seed=seed)
    use_cwcb = name == "gdn_cwcb_triadic"
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        return LanguageModel(
            vocab_size, 64, 4, 3, 96, lambda: TriadicMixer(64, 4, use_cwcb=use_cwcb, slices=slices)
        )


def build_triadic_patched(name, seed, slices=4):
    model = PatchedMQARModel("gdn", width=64, heads=4, layers=2, ffn=128, packs=4, seed=seed)
    if name == "gdn":
        return model
    if name == "gdn_cwcb":
        return PatchedMQARModel("gdn_cwcb", width=64, heads=4, layers=2, ffn=128, packs=4, seed=seed)
    use_cwcb = name == "gdn_cwcb_triadic"
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model.lm = LanguageModel(
            8192, 64, 4, 2, 128, lambda: TriadicMixer(64, 4, use_cwcb=use_cwcb, slices=slices)
        )
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=("wikitext", "patched_mqar", "both"), default="both")
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(20, 30)))
    parser.add_argument("--slices", type=int, default=4)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/triadic"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    arms = ("gdn", "gdn_cwcb", "gdn_triadic", "gdn_cwcb_triadic")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    wt = {}
    mq = {}

    if args.task in ("wikitext", "both"):
        if args.data_dir is None:
            raise ValueError("--data-dir is required for wikitext")
        train_split = PackedTokenSplit(args.data_dir / "train.bin")
        test_split = PackedTokenSplit(args.data_dir / "test.bin")
        for arm in arms:
            vals = []
            for seed in args.seeds:
                model = build_triadic_lm(arm, seed, slices=args.slices)
                train_wikitext_lm(model, train_split, seed=seed, device=args.device)
                vals.append(evaluate_wikitext_lm(model, test_split, device=args.device)["nll"])
            wt[arm] = vals

    if args.task in ("patched_mqar", "both"):
        for arm in arms:
            vals = []
            for seed in args.seeds:
                model = build_triadic_patched(arm, seed, slices=args.slices)
                options = dict(packs=4, seed=seed, data_seed=10_000 + seed, eval_seed=87_000_000)
                vals.append(train_and_eval_patched(model, device=args.device, **options)["accuracy"])
            mq[arm] = vals

    tests = {}
    if wt and mq:
        p1 = max(
            exact_sign_flip([c - b for b, c in zip(wt["gdn_cwcb_triadic"], wt["gdn_cwcb"])], "greater")[
                "p_sign_flip"
            ],
            exact_sign_flip([t - b for b, t in zip(wt["gdn_cwcb_triadic"], wt["gdn_triadic"])], "greater")[
                "p_sign_flip"
            ],
        )
        p2 = max(
            exact_sign_flip([b - c for b, c in zip(mq["gdn_cwcb_triadic"], mq["gdn_cwcb"])], "greater")[
                "p_sign_flip"
            ],
            exact_sign_flip([b - t for b, t in zip(mq["gdn_cwcb_triadic"], mq["gdn_triadic"])], "greater")[
                "p_sign_flip"
            ],
        )
        p3 = exact_sign_flip([c - t for c, t in zip(mq["gdn_cwcb"], mq["gdn_triadic"])], "greater")[
            "p_sign_flip"
        ]
        ph = holm_correction([p1, p2, p3])
        tests = {
            "T1": {"p": p1, "p_holm": ph[0]},
            "T2": {"p": p2, "p_holm": ph[1]},
            "T3": {"p": p3, "p_holm": ph[2]},
            "wt_cwcb_vs_triadic_ci95": paired_t_ci95(
                [t - c for c, t in zip(wt["gdn_cwcb"], wt["gdn_triadic"])]
            ),
        }

    report = {"wt_nll": wt, "mqar_acc": mq, "tests": tests}
    (args.output_dir / "stats.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

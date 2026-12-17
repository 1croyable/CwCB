from hashlib import sha256
import json
import math
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F

COMMON_DIR = Path(__file__).resolve().parent


def load_wt_metadata():
    return json.loads((COMMON_DIR / "wt_schedule.json").read_text(encoding="utf-8"))


def load_pg19_metadata():
    return json.loads((COMMON_DIR / "pg19_splits.json").read_text(encoding="utf-8"))


class PackedTokenSplit:

    def __init__(self, path, dtype="uint16"):
        self.path = Path(path)
        self.tokens = np.memmap(self.path, mode="r", dtype=np.dtype(dtype))

    def __len__(self):
        return int(self.tokens.shape[0])

    def batch(self, starts, token_count):
        rows = [np.asarray(self.tokens[int(s) : int(s) + token_count], dtype=np.int64) for s in starts]
        return torch.from_numpy(np.stack(rows))


class TrainingWindows:

    def __init__(self, corpus_tokens, length, token_budget, spans, seed):
        self.length = length
        self.seed = seed
        budget = min(token_budget, corpus_tokens)
        count = min(spans, max(1, budget // (length + 1)))
        size = budget // count
        offsets = np.linspace(0, corpus_tokens - size, count, dtype=np.int64)
        steps = np.arange(0, size - length, length, dtype=np.int64)
        self.starts = np.concatenate([s + steps for s in offsets])
        self._epoch = None
        self._order = None

    def batch(self, update, count):
        position = (update - 1) * count
        n = len(self.starts)
        pieces = []
        while count:
            epoch, index = divmod(position, n)
            if self._epoch != epoch:
                seq = np.random.SeedSequence([self.seed, epoch, 81017])
                self._order = np.random.default_rng(seq).permutation(n)
                self._epoch = epoch
            take = min(count, n - index)
            pieces.append(self.starts[self._order[index : index + take]])
            position += take
            count -= take
        return np.concatenate(pieces)

    def schedule_hash(self, updates, count):
        digest = sha256()
        for update in range(1, updates + 1):
            digest.update(self.batch(update, count).astype("<i8").tobytes())
        return digest.hexdigest()


def non_overlapping_starts(split, seq_len):
    return np.arange(0, len(split) - seq_len, seq_len, dtype=np.int64)


def pg19_book_windows(books, seq_len=1024):
    windows = []
    for book in books:
        pos = int(book["start"])
        end = int(book["end"])
        while pos + 1 < end:
            windows.append((pos, min(seq_len, end - pos - 1), book["id"]))
            pos += seq_len
    return windows


class BookWindowSampler:

    def __init__(self, books, length, seed):
        self.seed = seed
        ranges = [(int(b["start"]), int(b["end"])) for b in books]
        self.starts = np.concatenate(
            [np.arange(a, b - length, length, dtype=np.int64) for a, b in ranges if b - a > length]
        )
        self._epoch = None
        self._order = None

    def batch(self, update, count):
        result = []
        for offset in range((update - 1) * count, update * count):
            epoch, index = divmod(offset, len(self.starts))
            if epoch != self._epoch:
                self._order = np.random.default_rng(self.seed + epoch * 1000003).permutation(len(self.starts))
                self._epoch = epoch
            result.append(int(self.starts[self._order[index]]))
        return result


def evenly_spaced(windows, limit):
    if limit is None or len(windows) <= limit:
        return windows
    return [windows[i] for i in np.linspace(0, len(windows) - 1, limit, dtype=np.int64)]


def param_groups(model, weight_decay, lr=None):
    decay = []
    rest = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        name = name.lower()
        if param.ndim < 2 or name.endswith("bias") or "norm" in name:
            rest.append(param)
        else:
            decay.append(param)
    groups = [{"params": decay, "weight_decay": weight_decay}, {"params": rest, "weight_decay": 0.0}]
    if lr is not None:
        for group in groups:
            group["base_lr"] = lr
    return [g for g in groups if g["params"]]


def cosine_lr_scale(step, total_steps, warmup_steps, min_ratio=0.0):
    if step <= warmup_steps:
        return step / warmup_steps
    progress = (step - warmup_steps) / (total_steps - warmup_steps)
    return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))


def use_bf16(device):
    return torch.device(device).type == "cuda" and torch.cuda.is_bf16_supported()


def train_wikitext_lm(model, train_split, seed, *, updates=4000, device="cuda"):
    seq_len = 256
    batch_size = 16
    warmup = 200
    peak_lr = 9e-4
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = model.to(device)
    model.train()
    optimizer = torch.optim.AdamW(param_groups(model, 0.1), lr=peak_lr)
    sampler = TrainingWindows(len(train_split), seq_len, 10_000_000, 32, seed + 40000)
    expected = load_wt_metadata()["seed_schedules"].get(str(seed))
    if expected and updates == 4000:
        assert sampler.schedule_hash(updates, batch_size) == expected["training_order_sha256"]
    bf16 = use_bf16(device)

    for step in range(1, updates + 1):
        lr = peak_lr * cosine_lr_scale(step, 4000, warmup, min_ratio=0.1)
        for group in optimizer.param_groups:
            group["lr"] = lr
        batch = train_split.batch(sampler.batch(step, batch_size), seq_len + 1).to(device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(torch.device(device).type, dtype=torch.bfloat16, enabled=bf16):
            logits = model(batch[:, :-1])
        loss = F.cross_entropy(logits.float().flatten(0, 1), batch[:, 1:].flatten())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
    return model


@torch.no_grad()
def evaluate_wikitext_lm(model, test_split, seq_len=256, batch_size=32, device="cuda"):
    model.eval()
    starts = non_overlapping_starts(test_split, seq_len)
    bf16 = use_bf16(device)
    total = 0.0
    count = 0
    for offset in range(0, len(starts), batch_size):
        batch = test_split.batch(starts[offset : offset + batch_size], seq_len + 1).to(device)
        with torch.autocast(torch.device(device).type, dtype=torch.bfloat16, enabled=bf16):
            logits = model(batch[:, :-1])
        loss = F.cross_entropy(logits.float().flatten(0, 1), batch[:, 1:].flatten(), reduction="sum")
        total += float(loss)
        count += batch[:, 1:].numel()
    nll = total / count
    return {"nll": nll, "ppl": math.exp(nll), "tokens": count, "windows": len(starts)}

"""Train AlphaFold from scratch.

  python train.py --config tiny --steps 20000 --out runs/tiny
  python train.py --overfit 1UBQ_1 --steps 1000        # sanity check: memorise one protein
  python train.py --config medium --msa_dir data/msas --bf16 --workers 8 --resume auto --out runs/medium  # GPU
"""
import argparse
import copy
import json
import math
import os
import random
import time

import torch

from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from alphafold.config import model_config
from alphafold.data import load_example, make_features
from alphafold.loss import alphafold_loss
from alphafold.metrics import evaluate_structure
from alphafold.model.alphafold import AlphaFold


def lr_at(step, t):
    warm = min(1.0, (step + 1) / t.warmup_steps)
    return t.lr * warm * t.decay_factor ** (step // t.decay_every)


@torch.no_grad()
def ema_update(ema, model, decay):
    for pe, p in zip(ema.parameters(), model.parameters()):
        pe.mul_(decay).add_(p.detach(), alpha=1 - decay)


class TrainStream(IterableDataset):
    """Endless stream of cropped, featurised training examples (runs inside DataLoader workers).

    Chains are loaded lazily and cached per worker. A chain cached without an MSA is reloaded
    once its .a3m appears, so training can start while MSAs are still downloading.
    """

    def __init__(self, names, proc, msa_dir, data_cfg, max_msa_rows):
        self.names, self.proc, self.msa_dir = names, proc, msa_dir
        self.data_cfg, self.max_msa_rows = data_cfg, max_msa_rows

    def _get(self, cache, name):
        ex = cache.get(name)
        if ex is None or (self.msa_dir and ex["msa"].shape[0] == 1
                          and os.path.exists(os.path.join(self.msa_dir, name + ".a3m"))):
            ex = cache[name] = load_example(os.path.join(self.proc, name + ".npz"), self.msa_dir,
                                            self.max_msa_rows)
        return ex

    def __iter__(self):
        info = get_worker_info()
        if info is not None:
            torch.set_num_threads(1)  # many workers x many threads would oversubscribe the CPU
        seed = torch.initial_seed() % 2 ** 31 + (info.id if info else 0)
        rng = random.Random(seed)
        cache = {}
        while True:
            ex = self._get(cache, rng.choice(self.names))
            n_rec = rng.randint(1, self.data_cfg.max_recycling_iters + 1)  # uniform number of recycles
            b = make_features(ex, self.data_cfg, n_rec, train=True, seed=rng.randrange(2 ** 31))
            b["has_msa"] = torch.tensor(float(ex["msa"].shape[0] > 1))
            yield b


@torch.no_grad()
def evaluate(model, examples, cfg, device, bf16=False, max_len=256):
    model.eval()
    scores = []
    for ex in examples:
        if len(ex["aatype"]) > max_len:
            continue
        b = make_features(ex, cfg.data, cfg.data.max_recycling_iters + 1, train=False, seed=0)
        b = {k: v.to(device) for k, v in b.items()}
        with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=bf16):
            out = model(b)
        scores.append(evaluate_structure(out, b))
    model.train()
    return {k: sum(s[k] for s in scores) / len(scores) for k in scores[0]} if scores else {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="tiny", choices=["tiny", "medium", "full", "finetune"])
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--msa_dir", default=None, help="directory of <id>.a3m files (default: single sequence)")
    ap.add_argument("--out", default="runs/tiny")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--eval_every", type=int, default=1000)
    ap.add_argument("--n_eval", type=int, default=20)
    ap.add_argument("--overfit", default=None, help="train and evaluate on this single entry")
    ap.add_argument("--resume", default=None, help="checkpoint path, or 'auto' to continue <out>/checkpoint.pt")
    ap.add_argument("--bf16", action="store_true", help="bf16 autocast for the trunk (GPU)")
    ap.add_argument("--workers", type=int, default=0, help="DataLoader worker processes")
    ap.add_argument("--accum", type=int, default=1, help="gradient accumulation (examples per update)")
    ap.add_argument("--max_msa_rows", type=int, default=4096)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--grad_ckpt", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if args.threads:
        torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    cfg = model_config(args.config)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    proc = os.path.join(args.data_dir, "processed")
    if args.overfit:
        split = {"train": [args.overfit], "val": [args.overfit]}
    else:
        with open(os.path.join(args.data_dir, "split.json")) as f:
            split = json.load(f)
    def load_val():
        return [load_example(os.path.join(proc, i + ".npz"), args.msa_dir, args.max_msa_rows)
                for i in split["val"][:args.n_eval]]

    stream = TrainStream(split["train"], proc, args.msa_dir, cfg.data, args.max_msa_rows)
    loader = iter(DataLoader(stream, batch_size=None, num_workers=args.workers, pin_memory=device == "cuda",
                             prefetch_factor=4 if args.workers else None, persistent_workers=args.workers > 0))
    print(f"{len(split['train'])} training chains, {min(args.n_eval, len(split['val']))} validation chains, "
          f"device {device}{' (bf16)' if args.bf16 else ''}")

    model = AlphaFold(cfg.model, grad_ckpt=args.grad_ckpt).to(device)
    ema = copy.deepcopy(model)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.train.lr, eps=1e-6)
    step, best = 0, -1.0
    if args.resume == "auto":
        args.resume = os.path.join(args.out, "checkpoint.pt")
        args.resume = args.resume if os.path.exists(args.resume) else None
    if args.resume:
        print(f"resuming from {args.resume}")
        ck = torch.load(args.resume, map_location=device)
        model.load_state_dict(ck["model"])
        ema.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"])
        step, best = ck["step"], ck.get("best", -1.0)
    print(f"{sum(p.numel() for p in model.parameters()) / 1e6:.2f}M parameters")

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "config.json"), "w") as f:
        json.dump(cfg, f, indent=1)
    log = open(os.path.join(args.out, "log.jsonl"), "a")
    t0, running = time.time(), {}
    while step < args.steps:
        for g in opt.param_groups:
            g["lr"] = lr_at(step, cfg.train)
        metrics, has_msa = {}, 0.0
        for _ in range(args.accum):
            b = {k: v.to(device, non_blocking=True) for k, v in next(loader).items()}
            has_msa += b.pop("has_msa").item() / args.accum
            with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=args.bf16):
                out = model(b)
            loss, m = alphafold_loss(out, b, cfg.loss, cfg.model,
                                     clamp_fape=random.random() > cfg.loss.fape_unclamped_frac)
            (loss / args.accum).backward()
            m["loss"] = loss.item()
            for k, v in m.items():
                metrics[k] = metrics.get(k, 0.0) + v / args.accum
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
        if math.isfinite(gnorm.item()):
            opt.step()
            ema_update(ema, model, cfg.train.ema_decay if step > cfg.train.warmup_steps else 0.0)
        opt.zero_grad(set_to_none=True)
        step += 1
        metrics["grad_norm"], metrics["frac_with_msa"] = gnorm.item(), has_msa
        for k, v in metrics.items():
            running[k] = running.get(k, v) * 0.98 + v * 0.02
        if step % 50 == 0:
            rate = 50 / (time.time() - t0)
            t0 = time.time()
            print(f"step {step:6d}  loss {running['loss']:.3f}  fape_bb {running['fape_bb']:.3f}  "
                  f"fape_sc {running['fape_sc']:.3f}  dist {running['distogram']:.3f}  "
                  f"lddt {running['lddt_ca']:.3f}  msa {running['frac_with_msa']:.2f}  "
                  f"lr {lr_at(step, cfg.train):.1e}  {rate:.2f} it/s", flush=True)
            log.write(json.dumps({"step": step, "type": "train", **running}) + "\n")
            log.flush()
        if step % args.eval_every == 0 or step == args.steps:
            ev = evaluate(model if args.overfit else ema, load_val(), cfg, device, args.bf16)  # EMA lags in short runs
            print(f"[eval step {step}] " + "  ".join(f"{k} {v:.3f}" for k, v in ev.items()), flush=True)
            log.write(json.dumps({"step": step, "type": "eval", **ev}) + "\n")
            log.flush()
            ck = {"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
                  "step": step, "config": cfg, "best": max(best, ev.get("lddt_ca", -1.0))}
            torch.save(ck, os.path.join(args.out, "checkpoint.pt.tmp"))
            os.replace(os.path.join(args.out, "checkpoint.pt.tmp"), os.path.join(args.out, "checkpoint.pt"))
            if ev.get("lddt_ca", -1.0) > best:
                best = ev["lddt_ca"]
                torch.save(ck, os.path.join(args.out, "best.pt"))


if __name__ == "__main__":
    main()

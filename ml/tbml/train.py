"""Train the heatmap fingertip model.

  uv run python -m tbml.train --name smoke --train-limit 2000 --epochs 1   # pipeline check
  uv run python -m tbml.train --name base --epochs 40 --batch 64            # real run (GPU)
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import ML_ROOT, HandCropDataset, decode_heatmaps
from .metrics import KeypointMeter
from .model import HeatmapNet, heatmap_loss
from .sets import get_records


def pick_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def evaluate(model: HeatmapNet, loader: DataLoader, device: torch.device, max_batches: int | None = None) -> dict:
    model.eval()
    meter = KeypointMeter()
    losses = []
    for b, (img, hm, w, kps, box, _) in enumerate(loader):
        if max_batches is not None and b >= max_batches:
            break
        pred = model(img.to(device))
        losses.append(heatmap_loss(pred, hm.to(device), w.to(device)).item())
        coords, _ = decode_heatmaps(pred.float().cpu().numpy(), model.stride)
        meter.update(coords, kps.numpy(), w.numpy(), box.numpy())
    return {"loss": float(np.mean(losses)) if losses else float("nan"), **meter.summary()}


def _worker_init(_):
    torch.set_num_threads(1)


def make_loader(split: str, args, train: bool, limit: int | None) -> DataLoader:
    ds = HandCropDataset(get_records(split, limit, seed=args.seed), input_size=args.size, sigma=args.sigma, train=train)
    return DataLoader(
        ds, batch_size=args.batch, shuffle=train, num_workers=args.workers, drop_last=train,
        persistent_workers=args.workers > 0, pin_memory=torch.cuda.is_available(), worker_init_fn=_worker_init,
    )


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", required=True, help="run directory under runs/")
    p.add_argument("--backbone", default="mnv3_large", choices=["mnv3_large", "mnv3_small"])
    p.add_argument("--no-pretrained", action="store_true", help="skip ImageNet weights")
    p.add_argument("--size", type=int, default=192)
    p.add_argument("--sigma", type=float, default=2.0)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--train-limit", type=int, default=None, help="random subset of train (CPU runs)")
    p.add_argument("--val-limit", type=int, default=1000)
    p.add_argument("--max-minutes", type=float, default=None, help="stop training after this long")
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=None, help="torch CPU threads for the model")
    args = p.parse_args(argv)

    torch.manual_seed(args.seed)
    if args.threads:
        torch.set_num_threads(args.threads)
    device = pick_device(args.device)
    run = ML_ROOT / "runs" / args.name
    run.mkdir(parents=True, exist_ok=True)
    (run / "args.json").write_text(json.dumps(vars(args), indent=2))

    train_loader = make_loader("train", args, True, args.train_limit)
    val_loader = make_loader("val", args, False, args.val_limit)
    model = HeatmapNet(args.backbone, pretrained=not args.no_pretrained).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"device={device} params={n_params / 1e6:.2f}M train={len(train_loader.dataset)} val={len(val_loader.dataset)}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    total = args.epochs * len(train_loader)
    warmup = min(500, total // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warmup if s < warmup else 0.5 * (1 + math.cos(math.pi * (s - warmup) / max(1, total - warmup)))
    )

    log = open(run / "log.jsonl", "a")
    best, step, t0 = -1.0, 0, time.time()
    stop = False
    for epoch in range(args.epochs):
        model.train()
        running, seen, te = 0.0, 0, time.time()
        for img, hm, w, *_ in train_loader:
            loss = heatmap_loss(model(img.to(device)), hm.to(device), w.to(device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            running += loss.item() * img.shape[0]
            seen += img.shape[0]
            step += 1
            if step % 20 == 0:
                rate = seen / (time.time() - te)
                print(f"epoch {epoch} step {step}/{total} loss {running / seen:.3f} ({rate:.0f} img/s)", flush=True)
            if args.max_minutes and time.time() - t0 > args.max_minutes * 60:
                stop = True
                break

        metrics = evaluate(model, val_loader, device)
        rec = {"epoch": epoch, "step": step, "train_loss": running / max(seen, 1), "minutes": (time.time() - t0) / 60,
               **{f"val_{k}": v for k, v in metrics.items()}}
        print(json.dumps(rec), flush=True)
        log.write(json.dumps(rec) + "\n")
        log.flush()
        ckpt = {"model": model.state_dict(), "backbone": args.backbone, "size": args.size, "epoch": epoch, "val": metrics}
        torch.save(ckpt, run / "last.pt")
        if metrics.get("tip_pck@0.1", 0) > best:
            best = metrics["tip_pck@0.1"]
            torch.save(ckpt, run / "best.pt")
        if stop:
            print(f"stopped after --max-minutes {args.max_minutes}")
            break
    print(f"best val tip_pck@0.1 = {best:.3f}  ->  {run / 'best.pt'}")


if __name__ == "__main__":
    main()

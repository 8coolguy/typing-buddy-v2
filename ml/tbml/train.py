"""Train the heatmap fingertip model.

  uv run python -m tbml.train --name smoke --train-limit 2000 --epochs 1   # pipeline check
  uv run python -m tbml.train --name base --epochs 40 --batch 64            # real run (GPU)
  uv run python -m tbml.train --name base --epochs 40 --batch 64 --resume   # continue after a disconnect
  uv run python -m tbml.train --name ft --init runs/base/best.pt --extra mine --epochs 3 --lr 2e-4  # fine-tune

--resume continues from runs/<name>/last.pt (saved after every epoch and when --max-minutes
stops a run), restoring the model, optimizer, LR schedule, step and best score. Keep --epochs,
--batch and --train-limit the same as the original run so the schedule lines up.
"""

from __future__ import annotations

import os
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import ML_ROOT, HandCropDataset, decode_heatmaps, load_jsonl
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
    recs = get_records(split, limit, seed=args.seed)
    if train:
        for name in args.extra:  # our own typing sessions (tbml.sessions autolabel), repeated to matter
            extra = load_jsonl(ML_ROOT / "data" / "processed" / f"sessions_{name}.jsonl")
            print(f"+ sessions_{name}: {len(extra)} hands x {args.extra_repeat}")
            recs = recs + extra * args.extra_repeat
    ds = HandCropDataset(recs, input_size=args.size, sigma=args.sigma, train=train)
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
    p.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    p.add_argument("--train-limit", type=int, default=None, help="random subset of train (CPU runs)")
    p.add_argument("--val-limit", type=int, default=1000)
    p.add_argument("--max-minutes", type=float, default=None, help="stop training after this long")
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=None, help="torch CPU threads for the model")
    p.add_argument("--resume", action="store_true", help="continue from runs/<name>/last.pt if it exists")
    p.add_argument("--init", help="start from this checkpoint's weights (fine-tuning), e.g. runs/colab_large/best.pt")
    p.add_argument("--extra", action="append", default=[], metavar="NAME",
                   help="also train on data/processed/sessions_NAME.jsonl (repeatable)")
    p.add_argument("--extra-repeat", type=int, default=20, help="how many times each session hand is repeated per epoch")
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
    model = HeatmapNet(args.backbone, pretrained=not args.no_pretrained and not args.init).to(device)
    if args.init and not (args.resume and (run / "last.pt").exists()):
        init = torch.load(args.init, map_location=device, weights_only=False)
        if init["backbone"] != args.backbone:
            raise SystemExit(f"--init is a {init['backbone']} checkpoint but --backbone is {args.backbone}")
        model.load_state_dict(init["model"])
        print(f"initialised from {args.init}")
    n_params = sum(p.numel() for p in model.parameters())
    print(f"device={device} params={n_params / 1e6:.2f}M train={len(train_loader.dataset)} val={len(val_loader.dataset)}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    total = args.epochs * len(train_loader)
    warmup = min(500, total // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warmup if s < warmup else 0.5 * (1 + math.cos(math.pi * (s - warmup) / max(1, total - warmup)))
    )

    best, step, epoch = -1.0, 0, 0
    last_path = run / "last.pt"
    if args.resume and last_path.exists():
        ckpt = torch.load(last_path, map_location=device, weights_only=False)
        if "optimizer" not in ckpt:
            raise SystemExit(f"{last_path} has no optimizer state (saved by an older version); can't resume")
        if ckpt.get("total_steps") != total:
            print(f"warning: run had {ckpt.get('total_steps')} total steps, now {total}; the LR schedule will shift")
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["optimizer"])
        sched.load_state_dict(ckpt["scheduler"])
        step, epoch, best = ckpt["step"], ckpt["epoch"] + 1, ckpt["best"]
        torch.set_rng_state(ckpt["torch_rng"])
        print(f"resumed {last_path} at epoch {epoch}, step {step}/{total}, best tip_pck@0.1 {best:.3f}")
    elif args.resume:
        print(f"--resume: no {last_path} yet, starting fresh")

    log = open(run / "log.jsonl", "a")
    t0 = time.time()
    stop = False
    # Step-driven so a run stopped mid-epoch (--max-minutes) resumes without losing schedule steps.
    while step < total and not stop:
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
            if step >= total:
                break
            if args.max_minutes and time.time() - t0 > args.max_minutes * 60:
                stop = True
                break

        metrics = evaluate(model, val_loader, device)
        rec = {"epoch": epoch, "step": step, "train_loss": running / max(seen, 1), "minutes": (time.time() - t0) / 60,
               **{f"val_{k}": v for k, v in metrics.items()}}
        print(json.dumps(rec), flush=True)
        log.write(json.dumps(rec) + "\n")
        log.flush()
        if metrics.get("tip_pck@0.1", 0) > best:
            best = metrics["tip_pck@0.1"]
            torch.save({"model": model.state_dict(), "backbone": args.backbone, "size": args.size,
                        "epoch": epoch, "val": metrics}, run / "best.pt")
        ckpt = {"model": model.state_dict(), "backbone": args.backbone, "size": args.size, "epoch": epoch,
                "val": metrics, "optimizer": opt.state_dict(), "scheduler": sched.state_dict(), "step": step,
                "total_steps": total, "best": best, "torch_rng": torch.get_rng_state()}
        tmp = last_path.with_suffix(".tmp")
        torch.save(ckpt, tmp)
        tmp.replace(last_path)  # atomic, so a disconnect mid-save can't corrupt last.pt
        epoch += 1
        if stop:
            print(f"stopped after --max-minutes {args.max_minutes}; continue with --resume")
    print(f"best val tip_pck@0.1 = {best:.3f}  ->  {run / 'best.pt'}")


if __name__ == "__main__":
    main()

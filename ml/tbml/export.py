"""Export a checkpoint to ONNX, check parity with PyTorch, optionally quantise to INT8,
and benchmark batch-1 CPU latency and accuracy for each variant.

  uv run python -m tbml.export runs/smoke/best.pt --int8
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from .data import HandCropDataset, decode_heatmaps
from .evaluate import load_model
from .metrics import KeypointMeter
from .sets import get_records


def export_onnx(model, size: int, path: Path):
    dummy = torch.randn(1, 3, size, size)
    torch.onnx.export(
        model, (dummy,), str(path), input_names=["image"], output_names=["heatmaps"],
        dynamic_axes={"image": {0: "batch"}, "heatmaps": {0: "batch"}}, opset_version=18, dynamo=False,
    )


def quantize_int8(fp32: Path, out: Path, calib: np.ndarray):
    from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.it = iter(calib)

        def get_next(self):
            x = next(self.it, None)
            return None if x is None else {"image": x[None]}

    pre = out.with_suffix(".pre.onnx")
    quant_pre_process(str(fp32), str(pre))
    quantize_static(str(pre), str(out), Reader(), quant_format=QuantFormat.QDQ,
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8, per_channel=True)
    pre.unlink(missing_ok=True)


def session(path: Path, threads: int) -> ort.InferenceSession:
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


def bench(run_fn, x: np.ndarray, warmup: int = 10, iters: int = 100) -> dict:
    for _ in range(warmup):
        run_fn(x)
    times = []
    for _ in range(iters):
        t = time.perf_counter()
        run_fn(x)
        times.append((time.perf_counter() - t) * 1000)
    t = np.array(times)
    return {"p50_ms": float(np.percentile(t, 50)), "p95_ms": float(np.percentile(t, 95)), "mean_ms": float(t.mean())}


def accuracy(run_fn, samples, stride: int) -> dict:
    meter = KeypointMeter()
    for img, _, w, kps, box, _ in samples:
        coords, _ = decode_heatmaps(run_fn(img.numpy()[None]), stride)
        meter.update(coords, kps.numpy()[None], w.numpy()[None], box.numpy()[None])
    return meter.summary()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint")
    p.add_argument("--int8", action="store_true", help="also build a calibrated static INT8 model")
    p.add_argument("--calib", type=int, default=200, help="calibration crops (from val)")
    p.add_argument("--eval-split", default="test_frei")
    p.add_argument("--eval-limit", type=int, default=500)
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args(argv)

    torch.set_num_threads(args.threads)
    model, ckpt = load_model(args.checkpoint, torch.device("cpu"))
    size, stride = ckpt["size"], model.stride
    run = Path(args.checkpoint).parent
    fp32 = run / "model.onnx"
    export_onnx(model, size, fp32)
    print(f"exported {fp32} ({fp32.stat().st_size / 1e6:.1f} MB)")

    ds = HandCropDataset(get_records(args.eval_split, args.eval_limit), input_size=size, train=False)
    samples = [ds[i] for i in range(len(ds))]
    x = samples[0][0].numpy()[None]

    sess = session(fp32, args.threads)
    with torch.no_grad():
        ref = model(torch.from_numpy(x)).numpy()
    diff = float(np.abs(sess.run(None, {"image": x})[0] - ref).max())
    print(f"ONNX vs PyTorch max |diff| = {diff:.2e}")

    variants = {
        "pytorch_fp32": lambda a: model(torch.from_numpy(a)).detach().numpy(),
        "onnx_fp32": lambda a: sess.run(None, {"image": a})[0],
    }
    if args.int8:
        val = HandCropDataset(get_records("val", args.calib, seed=1), input_size=size, train=False)
        calib = np.stack([val[i][0].numpy() for i in range(len(val))])
        int8 = run / "model.int8.onnx"
        quantize_int8(fp32, int8, calib)
        print(f"quantised {int8} ({int8.stat().st_size / 1e6:.1f} MB)")
        sess8 = session(int8, args.threads)
        variants["onnx_int8"] = lambda a: sess8.run(None, {"image": a})[0]

    report = {"input": [1, 3, size, size], "threads": args.threads, "onnx_max_abs_diff": diff, "variants": {}}
    with torch.no_grad():
        for name, fn in variants.items():
            r = {**bench(fn, x), **accuracy(fn, samples, stride)}
            report["variants"][name] = r
            print(f"{name:13s} p50 {r['p50_ms']:6.2f} ms  p95 {r['p95_ms']:6.2f} ms  "
                  f"tip_pck@0.1 {r['tip_pck@0.1']:.3f}  tip_err {r['tip_err_px']:.2f}px")
    (run / "export.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

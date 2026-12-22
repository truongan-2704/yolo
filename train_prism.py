"""Train and resume YOLO11-Prism experiments with the local Ultralytics fork."""

import argparse
import hashlib
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent

os.environ.update(
    YOLO_OFFLINE="true",
    YOLO_AUTOINSTALL="false",
    NO_ALBUMENTATIONS_UPDATE="1",
    WANDB_MODE="disabled",
    YOLO_CONFIG_DIR=str(ROOT / ".config"),
    MPLBACKEND="Agg",
    HF_HUB_OFFLINE="1",
    PRISM_LOCAL_AMP_CHECK="1",
    CUBLAS_WORKSPACE_CONFIG=":4096:8",
)
sys.path.insert(1, str(ROOT / "vendor"))
import torch
from matplotlib import get_data_path
from prism_study.study import DATA, MODELS, METRICS, reset_validation, save_report
from ultralytics import YOLO
from prism_study.make_split import build
import ultralytics
from ultralytics.utils import SETTINGS, USER_CONFIG_DIR

if Path(ultralytics.__file__).resolve().parent != ROOT / "ultralytics":
    raise RuntimeError("Wrong ultralytics package")
SETTINGS.update(
    {
        k: False
        for k in (
            "sync",
            "clearml",
            "comet",
            "dvc",
            "hub",
            "mlflow",
            "neptune",
            "raytune",
            "tensorboard",
            "wandb",
        )
    }
)
font = Path(get_data_path()) / "fonts/ttf/DejaVuSans.ttf"
if font.exists():
    shutil.copyfile(font, USER_CONFIG_DIR / "Arial.ttf")
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.set_num_threads(min(4, os.cpu_count() or 1))

UPGRADES = ["yolo11n", "full", "stable", "centered", "stable-centered"]
PAPER = ["yolo11n", "full"] + sorted(
    set(MODELS) - {"yolo11n", "full", "centered", "stable-centered"}
)


def verify(data):
    """Fingerprint code, model definitions, and the ordered input dataset."""
    h = hashlib.sha256()
    files = [
        Path(__file__),
        ROOT / "ultralytics/cfg/default.yaml",
        *MODELS.values(),
        *sorted((ROOT / "ultralytics").rglob("*.py")),
        ROOT / "prism_study/study.py",
        ROOT / "prism_study/make_split.py",
    ]
    for f in files:
        h.update(f.relative_to(ROOT).as_posix().encode())
        h.update(f.read_bytes().replace(b"\r\n", b"\n"))
    for key in ("train", "val", "test"):
        h.update(key.encode())
        for line in (
            (data.parent / (key + ".txt")).read_text(encoding="utf8").splitlines()
        ):
            image = Path(line)
            label = image.parent.parent / "labels" / (image.stem + ".txt")
            h.update(image.name.encode())
            h.update(hashlib.sha256(image.read_bytes()).digest())
            h.update(
                hashlib.sha256(label.read_bytes().replace(b"\r\n", b"\n")).digest()
            )
    return h.hexdigest()


def split(smoke, source, out):
    build(source, out)
    ids = set()
    for key, total in zip(("train", "val", "test"), (823, 203, 104)):
        path = out / (key + ".txt")
        lines = path.read_text(encoding="utf8").splitlines()
        group = {Path(s).name.split(".rf.")[0] for s in lines}
        if len(lines) != total or ids.intersection(group):
            raise ValueError("Unexpected split: " + key)
        ids.update(group)
        if smoke and key != "test":
            path.write_text("\n".join(lines[:8]) + "\n", encoding="utf8")
    return out / "data.yaml"


def atomic_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False))
    tmp.replace(path)


def train(args, data, output, variant, seed):
    name = f"{variant}-seed{seed}-{args.precision}"
    folder = output / name
    last, best = [folder / "weights" / f"{k}.pt" for k in ("last", "best")]
    resumed = last.exists()
    if folder.exists() and not resumed:
        if (folder / "results.csv").exists():
            raise RuntimeError(f"Incomplete run, missing last.pt: {folder}")
    epochs = 2 if args.smoke else 250
    if resumed:
        ckpt = torch.load(last, map_location="cpu", weights_only=False)
        saved = ckpt["train_args"]
        if (
            saved["seed"] != seed
            or saved["amp"] != args.amp
            or saved["epochs"] != epochs
            or Path(saved["save_dir"]) != folder
            or Path(saved["data"]) != data
        ):
            raise RuntimeError(f"Checkpoint configuration mismatch in {folder}")
        finished = ckpt["epoch"] < 0 or ckpt["epoch"] + 1 >= epochs
        del ckpt
        if finished:
            return YOLO(str(best)).val(
                data=str(data),
                device=0,
                batch=16,
                imgsz=640,
                half=False,
                workers=args.workers,
                project=str(folder),
                name="recheck",
                plots=False,
            )
    model = YOLO(str(last if resumed else MODELS[variant]), task="detect")
    model.add_callback("on_val_start", reset_validation)

    def verify_start(t):
        if t.amp != args.amp or t.save_dir.resolve() != folder or t.args.seed != seed:
            raise RuntimeError("Unexpected AMP, output path or seed")
        if args.stop_after_epoch:

            def pause(trainer):
                if not trainer.stop and trainer.epoch + 1 >= args.stop_after_epoch:
                    print("Paused after saving last.pt", flush=True)
                    raise SystemExit(0)

            t.add_callback("on_model_save", pause)

    model.add_callback("on_train_start", verify_start)
    return model.train(
        data=str(data),
        epochs=epochs,
        patience=50,
        batch=8,
        imgsz=640,
        optimizer="AdamW",
        lr0=0.01,
        pretrained=False,
        amp=args.amp,
        deterministic=True,
        seed=seed,
        cache=False,
        plots=not args.smoke,
        device=0,
        workers=args.workers,
        project=str(output),
        name=name,
        exist_ok=True,
        resume=resumed,
    )


def main():
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group()
    g.add_argument("--models", nargs="+", choices=MODELS)
    g.add_argument("--paper", "--all-models", action="store_true")
    g.add_argument(
        "--upgrades", action="store_true", help="YOLO11n plus the 2x2 comparison"
    )
    g.add_argument("--all17", action="store_true")
    p.add_argument("--seeds", type=int, nargs="+", default=[42])
    p.add_argument("--data", type=Path, default=DATA)
    default = (
        Path("/kaggle/working/prism_runs")
        if Path("/kaggle/working").is_dir()
        else ROOT / "runs/prism"
    )
    p.add_argument("--output", type=Path, default=default)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument(
        "--amp", action="store_true", help="Separate mixed precision comparison"
    )
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--check-only", action="store_true")
    p.add_argument(
        "--stop-after-epoch", type=int, help="Pause after saving this absolute epoch"
    )
    args = p.parse_args()
    args.precision = "amp" if args.amp else "fp32"
    variants = args.models or (
        PAPER
        if args.paper
        else list(MODELS)
        if args.all17
        else ["stable-centered"]
        if args.smoke and not args.upgrades
        else UPGRADES
    )
    if len(set(variants)) != len(variants) or len(set(args.seeds)) != len(args.seeds):
        p.error("Duplicate models or seeds")
    if args.workers < 0 or any(seed < 0 or seed >= 2**32 for seed in args.seeds):
        p.error("Invalid workers or seed")
    if args.stop_after_epoch is not None and args.stop_after_epoch < 1:
        p.error("Epoch must be positive")
    output = args.output.resolve()
    if args.amp:
        output = output.parent / (output.name + "_amp")
    if args.smoke:
        output = output.parent / (output.name + "_smoke")
    split_dir = (
        ROOT / "prism_study" / ("smoke_split" if args.smoke else "split_by_source")
    )
    data = split(args.smoke, args.data.resolve(strict=True), split_dir)
    signature = verify(data)
    print(
        "Package",
        signature,
        "torch",
        torch.__version__,
        "device",
        torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
    )
    print("Models", variants, "seeds", args.seeds, flush=True)
    if args.check_only:
        for key in variants:
            m = YOLO(str(MODELS[key]), task="detect").model
            assert m.model[-1].nc == 9 and m.stride.tolist() == [8, 16, 32]
            print(key, sum(w.numel() for w in m.parameters()))
        print("PREFLIGHT PASS")
        return
    if not torch.cuda.is_available():
        p.error("Enable a CUDA GPU before training")
    output.mkdir(parents=True, exist_ok=True)
    meta = output / "protocol.json"
    protocol = dict(
        package=signature,
        precision=args.precision,
        smoke=args.smoke,
        workers=args.workers,
        split=[8, 8] if args.smoke else [823, 203, 104],
    )
    if meta.exists() and json.loads(meta.read_text()) != protocol:
        p.error("Different package or settings. Choose a separate --output")
    if not meta.exists() and any(output.iterdir()):
        p.error("Expected empty output or a previous experiment with protocol.json")
    atomic_json(meta, protocol)
    for f in data.parent.iterdir():
        if f.suffix in (".txt", ".yaml"):
            shutil.copyfile(f, output / f.name)

    def report():
        rows = [
            json.loads(f.read_text()) for f in sorted(output.glob("*/completed.json"))
        ]
        if rows:
            save_report(output, rows)

    report()
    for seed in args.seeds:
        for key in variants:
            folder = output / f"{key}-seed{seed}-{args.precision}"
            done = folder / "completed.json"
            best = folder / "weights/best.pt"
            if done.is_file() and not best.is_file():
                raise FileNotFoundError(best)
            if done.is_file():
                print("Skipping completed", folder)
                continue
            start = time.monotonic()
            result = train(args, data, output, key, seed)
            row = dict(
                model=key,
                seed=seed,
                precision_mode=args.precision,
                checkpoint=str(best.relative_to(output)),
                gpu=torch.cuda.get_device_name(0),
                torch=str(torch.__version__),
            )
            for metric in METRICS:
                row[metric] = 100 * float(result.results_dict[f"metrics/{metric}(B)"])
                if not math.isfinite(row[metric]):
                    raise ValueError(metric)
            if not best.exists():
                raise RuntimeError(str(best))
            atomic_json(done, row)
            report()
            print(
                "Completed",
                folder,
                round(time.monotonic() - start, 1),
                "seconds",
                flush=True,
            )


if __name__ == "__main__":
    main()

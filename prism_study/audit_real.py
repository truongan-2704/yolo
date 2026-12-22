"""Run a bounded CUDA diagnostic on a temporary copy of training and validation images."""

import random
import shutil
import tempfile
import torch
import yaml
from .study import DATA, MODELS, reset_validation
from ultralytics import YOLO
from ultralytics.nn.modules.prism_blocks import MomentContrastGate
from ultralytics.nn.modules.prism_gates import StableMCG


def run(folder, variant, amp):
    model = YOLO(str(MODELS[variant]), task="detect")
    seen = []
    ratios = []
    scales = []

    def gate_input(layer, args):
        if layer.training:
            x = args[0].detach().float()
            m = x.abs().mean((2, 3))
            ratios.append(
                (m.min(), ((x.square().mean((2, 3)) + 1e-6).sqrt() / (m + 1e-6)).max())
            )
            if args[0].requires_grad:
                args[0].register_hook(lambda g: seen.append(g.isfinite().all()))

    def start(t):
        assert t.amp == amp
        for block in t.model.modules():
            if isinstance(block, (MomentContrastGate, StableMCG)):
                block.register_forward_pre_hook(gate_input)

    def step(t):
        scales.append(t.scaler.get_scale())

    model.add_callback("on_val_start", reset_validation)
    model.add_callback("on_train_start", start)
    model.add_callback("on_train_batch_end", step)
    results = model.train(
        data=str(folder / "data.yaml"),
        epochs=2,
        patience=50,
        batch=8,
        imgsz=640,
        optimizer="AdamW",
        lr0=0.01,
        pretrained=False,
        amp=amp,
        device=0,
        deterministic=True,
        seed=42,
        cache=False,
        plots=False,
        workers=0,
        project=str(folder / "runs"),
        name=variant + str(amp),
        verbose=False,
    )
    assert model.trainer.best.is_file()
    assert len(scales) == 6
    print(
        "AUDIT",
        variant,
        amp,
        "scales",
        scales,
        "loss",
        model.trainer.loss_items.tolist(),
        "nonfinite_gate_grads",
        sum(not bool(g) for g in seen),
        "/",
        len(seen),
        "min_l1",
        min((float(m) for m, _ in ratios), default=None),
        "max_original_gamma",
        max((float(r) for _, r in ratios), default=None),
        "best_val",
        results.results_dict,
        flush=True,
    )


if __name__ == "__main__":
    import sys

    variants = sys.argv[1:] or ["full", "stable", "yolo11n"]
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    with tempfile.TemporaryDirectory() as tmp:
        folder = __import__("pathlib").Path(tmp)
        for split, n in [("train", 24), ("valid", 8)]:
            for sub in ["images", "labels"]:
                (folder / split / sub).mkdir(parents=True)
            for f in random.Random(42).sample(
                sorted((DATA.parent / split / "images").glob("*.jpg")), n
            ):
                shutil.copyfile(f, folder / split / "images" / f.name)
                shutil.copyfile(
                    f.parent.parent / "labels" / (f.stem + ".txt"),
                    folder / split / "labels" / (f.stem + ".txt"),
                )
        config = yaml.safe_load(DATA.read_text())
        config.pop("test")
        config["path"] = str(folder)
        (folder / "data.yaml").write_text(yaml.safe_dump(config))
        import os

        os.environ["PRISM_LOCAL_AMP_CHECK"] = "1"
        for amp in (False, True):
            for name in variants:
                run(folder, name, amp)

import csv
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "ultralytics/cfg/models/11/yolo11-Prism/study"
MODELS = {p.stem.removeprefix("prism-"): p for p in sorted(CONFIG.glob("*.yaml"))}
DATA = ROOT / "ultralytics/data/bccd_detection/data.yaml"

METRICS = ("precision", "recall", "mAP50", "mAP50-95")


def reset_validation(validator):
    # DetectionValidator skips metrics.process when no predictions match.
    # Discard previous epoch AP so that a zero-TP epoch scores zero.
    from ultralytics.utils.metrics import Metric

    validator.metrics.box = Metric()


def save_report(folder, rows):
    """Use final validation of best.pt, in percent, one equal vote per seed."""
    summary = []
    for model in sorted({r["model"] for r in rows}):
        group = [r for r in rows if r["model"] == model]
        line = dict(
            model=model,
            precision_mode=group[0]["precision_mode"],
            n=len(group),
            seeds=" ".join(str(r["seed"]) for r in group),
        )
        for key in METRICS:
            values = [r[key] for r in group]
            line[key + "_mean_pct"] = round(statistics.mean(values), 5)
            line[key + "_sd_pp"] = (
                round(statistics.stdev(values), 5) if len(values) > 1 else ""
            )
        summary.append(line)
    for filename, records in (("per_seed.csv", rows), ("summary.csv", summary)):
        with (folder / filename).open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    print("Report:", folder, flush=True)

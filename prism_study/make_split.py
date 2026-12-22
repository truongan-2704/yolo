"""Keep training files unchanged. Exclude repeated source IDs from held-out splits."""

from pathlib import Path
from collections import Counter
import argparse
import yaml
from .study import DATA


def build(data, output):
    cfg = yaml.safe_load(data.read_text(encoding="utf-8-sig"))
    base = data.parent
    if cfg.get("path"):
        base = (base / cfg["path"]).resolve()
    expected = [
        "Basofil",
        "Eosinofil",
        "Eritrosit",
        "Limfoblast",
        "Limfosit",
        "Monosit",
        "Myeoblast",
        "Neutrofil",
        "Platelet",
    ]
    names = cfg["names"]
    if isinstance(names, dict):
        names = [names[i] for i in range(len(names))]
    if names != expected or cfg["nc"] != 9:
        raise ValueError("Expected the Tanpa Augmentasi nine-class label order")
    used = set()
    output.mkdir(exist_ok=True, parents=True)
    for key in ("train", "val", "test"):
        folder = base / cfg[key]
        files = sorted(folder.glob("*.jpg"))
        if not files:
            raise FileNotFoundError(folder)

        def source(f):
            return f.name.split(".rf.")[0]

        keep = [f for f in files if source(f) not in used]
        used.update(source(f) for f in keep)
        counts = Counter()
        for f in keep:
            label = f.parent.parent / "labels" / (f.stem + ".txt")
            counts.update(
                int(line.split()[0])
                for line in label.read_text().splitlines()
                if line.strip()
            )
        print(key, len(keep), "of", len(files), sorted(counts.items()))
        if set(counts) != set(range(cfg["nc"])):
            raise ValueError("Missing classes")
        cfg[key] = key + ".txt"
        (output / cfg[key]).write_text(
            "".join(f.resolve().as_posix() + "\n" for f in keep), encoding="utf8"
        )
    cfg["path"] = output.resolve().as_posix()
    (output / "data.yaml").write_text(
        yaml.safe_dump(cfg, sort_keys=False), encoding="utf8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=DATA)
    build(parser.parse_args().data.resolve(), Path(__file__).parent / "split_by_source")

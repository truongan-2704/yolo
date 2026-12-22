"""Build a local Kaggle bundle, including the original dataset, without contacting any service."""

import hashlib
import importlib.metadata as md
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED, ZIP_STORED

from .study import DATA, ROOT


def main():
    target = ROOT / "prism_kaggle.zip"
    manifest = {}
    with ZipFile(target, "w", compression=ZIP_DEFLATED) as archive:

        def write(name, file):
            if name in manifest:
                raise ValueError(name)
            data = file.read_bytes()
            manifest[name] = hashlib.sha256(data).hexdigest()
            archive.writestr(
                name,
                data,
                compress_type=ZIP_STORED if name.endswith(".jpg") else ZIP_DEFLATED,
            )

        for name in ("train_prism.py", "PRISM.md", "requirements-prism.txt"):
            write(name, ROOT / name)
        for folder in ("prism_study", "ultralytics"):
            for file in sorted((ROOT / folder).rglob("*.py")):
                write(file.relative_to(ROOT).as_posix(), file)
        for file in sorted((ROOT / "ultralytics/cfg").rglob("*.yaml")):
            write(file.relative_to(ROOT).as_posix(), file)
        for file in (ROOT / "ultralytics/assets").glob("*.jpg"):
            write(file.relative_to(ROOT).as_posix(), file)
        write(DATA.relative_to(ROOT).as_posix(), DATA)
        for split, expected in (("train", 823), ("valid", 233), ("test", 119)):
            images = sorted((DATA.parent / split / "images").glob("*.jpg"))
            if len(images) != expected:
                raise ValueError(f"Unexpected image count in {split}")
            for image in images:
                for file in (
                    image,
                    image.parent.parent / "labels" / (image.stem + ".txt"),
                ):
                    write(file.relative_to(ROOT).as_posix(), file)
        for name in ("thop", "einops", "timm"):
            dist = md.distribution(name)
            for f in dist.files:
                if (
                    f.parts[0] == name and f.suffix in (".py", ".json", ".txt", ".yaml")
                ) or f.name in ("LICENSE", "METADATA"):
                    write("vendor/" + f.as_posix(), Path(dist.locate_file(f)))
        archive.writestr("manifest.json", json.dumps(manifest, sort_keys=True))
    with ZipFile(target) as archive:
        if archive.testzip() is not None:
            raise ValueError("Archive failed verification")
    print(target, target.stat().st_size, "bytes")


if __name__ == "__main__":
    main()

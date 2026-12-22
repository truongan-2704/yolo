from types import SimpleNamespace
from pathlib import Path
import numpy as np
import torch
from .study import MODELS, DATA, reset_validation
from .make_split import build
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
build(DATA, ROOT / "split_by_source")
from ultralytics.models.yolo.detect.val import DetectionValidator
from ultralytics.data.utils import check_det_dataset
from ultralytics.data.base import BaseDataset
from ultralytics.utils.metrics import DetMetrics

torch.set_num_threads(4)
v = object.__new__(DetectionValidator)
v.metrics = DetMetrics()
v.nc = 9
v.stats = dict(
    tp=[torch.zeros(1, 10, dtype=torch.bool)],
    conf=[torch.tensor([0.8])],
    pred_cls=[torch.tensor([0])],
    target_cls=[torch.tensor([0])],
    target_img=[torch.tensor([0])],
)
v.metrics.box.all_ap = np.full((1, 10), 0.7)
key = "metrics/mAP50-95(B)"
old = v.get_stats()[key]
reset_validation(v)
new = v.get_stats()[key]
assert np.isclose(old, 0.7) and new == 0
print("zero TP validation before/after", old, new)

data = check_det_dataset(str(ROOT / "split_by_source/data.yaml"), autodownload=False)
groups = set()
for split, n in zip(("train", "val", "test"), (823, 203, 104)):
    files = BaseDataset.get_img_files(
        SimpleNamespace(prefix="", fraction=1.0), data[split]
    )
    ids = {Path(f).name.split(".rf.")[0] for f in files}
    assert not groups.intersection(ids)
    groups.update(ids)
    assert len(files) == n and all(Path(f).is_file() for f in files)
    print(split, n, len(ids))
torch.manual_seed(42)
a = YOLO(str(MODELS["full"]), task="detect").model.eval()
b = YOLO(str(MODELS["wo-HP"]), task="detect").model.eval()
b.load_state_dict(
    {k.replace(".dualfreq.", ".spatial_op."): v for k, v in a.state_dict().items()}
)
from ultralytics.nn.modules.prism_blocks import DualFreqConv


class Zero(torch.nn.Module):
    def forward(self, x):
        return torch.zeros_like(x)


with torch.no_grad():
    x = torch.rand(1, 3, 320, 448)
    y = a(x)[0]
    for m in a.modules():
        if isinstance(m, DualFreqConv):
            m.hp_pool = Zero()
    assert torch.equal(a(x)[0], b(x)[0]) and not torch.equal(y, b(x)[0])
    print("noHP exact match after disabling only the DFDC residual")
    a = YOLO(str(MODELS["full"]), task="detect").model.eval()
    y = a(x)[0]
    a.fuse(verbose=False)
    torch.testing.assert_close(a(x)[0], y, rtol=1e-4, atol=1e-4)
    print("fused prediction matches")

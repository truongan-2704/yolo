from .study import CONFIG
import torch
from ultralytics import YOLO
from ultralytics.nn.modules.prism_gates import (
    GATES,
    stable_descriptor,
    CenteredSpatialGate,
    StableMCG,
)
from ultralytics.nn.modules.prism_blocks import (
    DualFreqConv,
    FreqSpatialRefine,
    MomentContrastGate,
)
from ultralytics.nn.modules.prism_ablation_blocks import DualFreqConv_NoHP
from ultralytics.utils.torch_utils import get_flops

torch.set_num_threads(4)
torch.manual_seed(42)
x = torch.zeros(2, 16, 8, 8)
x[1, :, 0, 0] = 1
d = stable_descriptor(x, torch.ones(1, 16, 1, 1))
assert torch.allclose(d[0], torch.ones(16)) and (d[1] > 7).all()
for lo, hi, pool in [(5, 3, 3), (7, 5, 5)]:
    a = DualFreqConv(16, lo, hi, pool).eval()
    b = DualFreqConv_NoHP(16, lo, hi).eval()
    b.load_state_dict(a.state_dict())
    ones = torch.ones_like(x)
    assert torch.equal(a.hp_pool(ones), ones)
    assert not torch.equal(a(ones), b(ones))

    class Zero(torch.nn.Module):
        def forward(self, x):
            return torch.zeros_like(x)

    a.hp_pool = Zero()
    assert torch.equal(a(x), b(x))

logits = torch.tensor([-10.0, 0.0, 10.0], requires_grad=True)
gain = 1 + CenteredSpatialGate()(logits)
assert 0.5 <= gain[0] < 1 and gain[1] == 1 and 1 < gain[2] <= 1.5
gain.sum().backward()
assert (logits.grad > 0).all()

counts = {}
for path in sorted(CONFIG.glob("prism-*.yaml")):
    name = path.stem[6:]
    net = YOLO(str(path), task="detect").model
    assert net.model[-1].nc == 9 and net.stride.tolist() == [8, 16, 32]
    modules = list(net.modules())

    def count(cls):
        return sum(isinstance(m, cls) for m in modules)

    assert count(FreqSpatialRefine) == (
        0 if name in ("baseline", "only-DFDC", "only-MCG", "wo-FASR") else 4
    )
    assert count(DualFreqConv_NoHP) == (9 if name == "wo-HP" else 0)
    assert count(DualFreqConv) == (
        0 if name in ("wo-HP", "baseline", "only-MCG", "only-FASR", "wo-DFDC") else 9
    )
    assert count(CenteredSpatialGate) == (
        4 if name in ("centered", "stable-centered") else 0
    )
    assert count(StableMCG) == (9 if name in ("stable", "stable-centered") else 0)
    if name in GATES:
        assert count(type(GATES[name](16))) == 9
    assert count(MomentContrastGate) == (
        9
        if name in ("full", "centered", "wo-HP", "wo-DFDC", "wo-FASR", "only-MCG")
        else 0
    )
    counts[name] = sum(p.numel() for p in net.parameters())
    net.eval()
    with torch.no_grad():
        out = net(torch.randn(1, 3, 640, 640))[0]
        assert out.shape == (1, 13, 8400) and out.isfinite().all()
    net.train()
    batch = dict(
        img=torch.rand(2, 3, 128, 128),
        batch_idx=torch.tensor([0.0, 1.0]),
        cls=torch.tensor([[0.0], [8.0]]),
        bboxes=torch.tensor([[0.5, 0.5, 0.2, 0.2], [0.3, 0.3, 0.1, 0.1]]),
    )
    from ultralytics.cfg import get_cfg

    net.args = get_cfg()
    loss, _ = net(batch)
    loss.sum().backward()
    assert loss.isfinite().all()
    assert all(
        p.grad is not None and p.grad.isfinite().all()
        for p in net.parameters()
        if p.requires_grad
    )
    print(name, counts[name], round(get_flops(net, 640), 3), flush=True)
assert (
    counts["full"]
    == counts["wo-HP"]
    == counts["stable"]
    == counts["centered"]
    == counts["stable-centered"]
)
baseline = YOLO(str(CONFIG / "yolo11n.yaml"), task="detect").model
assert baseline.model[-1].nc == 9 and baseline.stride.tolist() == [8, 16, 32]
assert not any(isinstance(m, DualFreqConv) for m in baseline.modules())
baseline.fuse(verbose=False)
print(
    "yolo11n fused",
    sum(p.numel() for p in baseline.parameters()),
    get_flops(baseline, 640),
)
print("PASS")

"""Synthetic stress test. Same inputs and gate weights for all modes."""

import torch
from ultralytics.nn.modules.prism_blocks import MomentContrastGate
from ultralytics.nn.modules.prism_gates import StableMCG

if __name__ == "__main__":
    torch.manual_seed(42)
    print(torch.cuda.get_device_name())
    ref = MomentContrastGate(16).cuda()
    alt = StableMCG(16).cuda()
    alt.load_state_dict(ref.state_dict())
    data = torch.randn(2, 16, 32, 32, device="cuda").half()
    for value in (1.0, 1e-4, 0.0):
        data[:, 0] = value
        for gate in (ref, alt):
            for amp in (False, True):
                gate.zero_grad(set_to_none=True)
                x = (data.clone() if amp else data.float()).requires_grad_()
                with torch.autocast("cuda", enabled=amp):
                    y = gate(x)
                y.float().sum().backward()
                print(
                    type(gate).__name__,
                    value,
                    "AMP" if amp else "FP32",
                    "finite output",
                    y.isfinite().all().item(),
                    "finite input gradient",
                    x.grad.isfinite().all().item(),
                )

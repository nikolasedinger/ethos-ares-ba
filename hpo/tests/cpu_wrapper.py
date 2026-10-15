"""Runs ethos_train on CPU for tests: maps cuda devices to cpu and replaces DDP by a pass-through."""
import sys
import torch as th
import torch.nn as nn

th.cuda.set_device = lambda *a, **k: None
_load = th.load
th.load = lambda *a, **k: _load(*a, **{**k, "map_location": "cpu"})


def _fix(a, k):
    a = tuple("cpu" if isinstance(x, (str, th.device)) and "cuda" in str(x) else x for x in a)
    if "device" in k and "cuda" in str(k["device"]):
        k["device"] = "cpu"
    return a, k


_tt, _mt = th.Tensor.to, nn.Module.to
th.Tensor.to = lambda self, *a, **k: _tt(self, *_fix(a, k)[0], **_fix(a, k)[1])
nn.Module.to = lambda self, *a, **k: _mt(self, *_fix(a, k)[0], **_fix(a, k)[1])


class PassDDP(nn.Module):
    def __init__(self, module, device_ids=None):
        super().__init__()
        self.module = module
        self.require_backward_grad_sync = True

    def forward(self, *a, **k):
        return self.module(*a, **k)

    @property
    def device(self):
        return next(self.module.parameters()).device


import ethos.train.run_training as rt  # noqa: E402
import ethos.train.utils as tu  # noqa: E402

rt.DDP = PassDDP
_co = tu.configure_optimizers
rt.configure_optimizers = lambda m, wd, lr, betas, dev: _co(m, wd, lr, betas, "cpu")
print("ethos from", rt.__file__, file=sys.stderr)
sys.argv = ["ethos_train"] + sys.argv[1:]
rt.main()

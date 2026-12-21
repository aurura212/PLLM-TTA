"""Opt-in attention contexts and restart state. No global backend changes."""

from contextlib import nullcontext
import copy
import random
import numpy as np
import torch


def attention(policy):
    if policy == "default":
        return nullcontext()
    if policy != "policy_math":
        raise ValueError("Unknown policy attention")
    from torch.nn.attention import sdpa_kernel, SDPBackend

    return sdpa_kernel(SDPBackend.MATH)


def seed(value):
    random.seed(value)
    np.random.seed(value)


def state():
    name, keys, pos, gauss, cached = np.random.get_state()
    return dict(
        python=random.getstate(), numpy=(name, keys.tolist(), pos, gauss, cached)
    )


def restore(payload):
    random.setstate(payload["python"])
    np.random.set_state(payload["numpy"])


def fixed_probe(model, sample, kwargs, path):
    """Use an identical current example twice before the real R2 update."""
    from pref_sdpo.diagnosis import tensor_hash
    from pref_sdpo.baselines import compute_method_sample_loss
    from pref_sdpo.gpu_guard import write, require_gpu_guard
    from pref_sdpo.replay import fingerprint

    device = kwargs["device"]
    require_gpu_guard(device, locked=True)
    params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    if any(p.grad is not None for _, p in params):
        raise ValueError("Fixed probe requires a clean optimizer boundary")
    initial = state()
    data = dict(
        sample=fingerprint(sample), weights={n: tensor_hash(p) for n, p in params}
    )
    try:
        for mode in ("default", "policy_math"):
            restore(initial)
            with torch.random.fork_rng(devices=[device.index or 0]):
                start = tensor_hash(torch.cuda.get_rng_state(device))
                loss, _ = compute_method_sample_loss(
                    model, sample=copy.deepcopy(sample), attention_policy=mode, **kwargs
                )
                if not loss.requires_grad:
                    raise ValueError("No fixed R2 policy gradient")
                with attention(mode):
                    loss.backward()
                data[mode] = dict(
                    rng=start,
                    loss=float(loss.detach()),
                    gradients={n: tensor_hash(p.grad) for n, p in params},
                )
                model.zero_grad(set_to_none=True)
    finally:
        model.zero_grad(set_to_none=True)
        restore(initial)
    write(path, data)

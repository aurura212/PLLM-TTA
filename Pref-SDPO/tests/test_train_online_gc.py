"""Pure-CPU tests for gradient checkpointing flag and helper in train_online."""

from __future__ import annotations

import sys
import types

# Provide lightweight stub for optional rm_eval import if absent in verl CPU env
if "rm_eval" not in sys.modules:
    sys.modules["rm_eval"] = types.ModuleType("rm_eval")

from pref_sdpo.train_online import _enable_gradient_checkpointing, parse_args


class _ModernGCModel:
    def __init__(self) -> None:
        self.gc_kwargs = None
        self.gc_called = False
        self.input_require_grads_called = False

    def gradient_checkpointing_enable(self, **kwargs):
        self.gc_called = True
        self.gc_kwargs = kwargs

    def enable_input_require_grads(self):
        self.input_require_grads_called = True


class _LegacyGCModel:
    def __init__(self) -> None:
        self.gc_called = False
        self.input_require_grads_called = False

    def gradient_checkpointing_enable(self):
        self.gc_called = True

    def enable_input_require_grads(self):
        self.input_require_grads_called = True


class _NoGCModel:
    pass


def test_enable_gradient_checkpointing_variants():
    modern = _ModernGCModel()
    assert _enable_gradient_checkpointing(modern) is True
    assert modern.gc_called is True
    assert modern.gc_kwargs == {"gradient_checkpointing_kwargs": {"use_reentrant": False}}
    assert modern.input_require_grads_called is True

    legacy = _LegacyGCModel()
    assert _enable_gradient_checkpointing(legacy) is True
    assert legacy.gc_called is True
    assert legacy.input_require_grads_called is True

    plain = _NoGCModel()
    assert _enable_gradient_checkpointing(plain) is False


def test_parse_args_gradient_checkpointing_flag():
    cfg_default = parse_args(["--output_dir", "/tmp/x"])
    assert cfg_default.gradient_checkpointing is False

    cfg_gc = parse_args(["--output_dir", "/tmp/x", "--gradient_checkpointing"])
    assert cfg_gc.gradient_checkpointing is True

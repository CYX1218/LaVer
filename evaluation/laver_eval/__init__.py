"""LaVer Ascend NPU standardized multimodal evaluation package."""

from __future__ import annotations

import sys
import types

__version__ = "0.1.0"

# Guard against optional video-only `decord` top-level imports in VLMEvalKit on Kunpeng aarch64.
try:
    import decord as _decord  # noqa: F401
except ImportError:
    _stub = types.ModuleType("decord")

    def _stub_getattr(name: str):
        if name.startswith("__"):
            raise AttributeError(name)

        def _unsupported(*_args, **_kwargs):
            raise RuntimeError("Native decord is required for video benchmarks; LaVer evaluates image benchmarks.")

        return _unsupported

    _stub.__getattr__ = _stub_getattr  # type: ignore[attr-defined]
    sys.modules.setdefault("decord", _stub)

__all__ = ["__version__"]

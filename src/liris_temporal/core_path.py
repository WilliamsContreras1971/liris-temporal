"""Return the vendored ``wavelet-au`` core module.

The source repository is ``wavelet-au``; this package vendors a pinned copy in
``wavelet_core.py`` so reviewers do not need a second checkout. The public
surface used here is limited to the wavelet transform, packing helpers and
metadata/checkpoint utilities.
"""

from __future__ import annotations

from types import ModuleType

from . import wavelet_core


def core() -> ModuleType:
    """Return the vendored core module (same API as ``wavelet-au/core.py``)."""
    return wavelet_core

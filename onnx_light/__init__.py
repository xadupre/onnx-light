"""
onnx-light is onnx fully rewritten in C++ without protobuf.
"""

from ._version import __version__
from .cpp_build import get_cpp_build_info


def diagnose(model, device="cpu", patterns=None, checks=None, dims=None):
    """Diagnoses a model without modifying it.

    Args:
        model: the ``ModelProto`` to diagnose.
        device: ``"cpu"`` or ``"cuda"``.
        patterns: patterns to evaluate, ``None`` for those registered for the device.
        checks: checks to run (globs accepted), ``None`` for all.
        dims: values of the symbolic dimensions.

    Returns:
        A report exposing ``diagnostics``, ``to_json()``, ``to_text()`` and ``to_markdown()``.
    """
    from .onnx_core import optimization

    return optimization.diagnose(
        model, device=device, patterns=patterns, checks=checks, dims=dims
    )

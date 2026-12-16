from __future__ import annotations

import os
import pathlib
import platform
import re
import shutil
import subprocess
import textwrap
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Callable, Iterable

if TYPE_CHECKING:
    from .onnx_lib.backend.test.case.base import TestCase


def find_standalone_executable(
    executable_name: str,
    relative_candidates: list[pathlib.Path | str],
    script_file: str | None,
    windows_build_configs: tuple[str, ...] | None = None,
    reason_out: list[str] | None = None,
) -> str | None:
    """Locates a standalone executable built from repository examples.

    Args:
        executable_name: Name used for PATH lookup fallback.
        relative_candidates: Candidate executable paths relative to repository root.
        script_file: Path to the calling script file used to locate repository root.
            The repository root is assumed to be three parent directories above
            this path.
        windows_build_configs: Optional Windows build configuration folder names.
        reason_out: Optional list that, when provided, receives a human-readable
            string describing why the executable could not be located when this
            function returns ``None``. Useful for surfacing the cause (CI mode,
            missing build artifacts, not on ``PATH``) in user-facing diagnostics.

    Returns:
        The discovered executable path. Returns ``None`` when the
        ``CI`` environment variable is enabled (unless ``CICPP`` is also
        enabled to opt back in), or when no candidate file exists and
        PATH lookup does not find the executable.
    """
    ci_env_value = os.environ.get("CI", "").lower()
    cicpp_env_value = os.environ.get("CICPP", "").lower()
    cicpp_enabled = cicpp_env_value in {"1", "true", "yes"}
    if ci_env_value in {"1", "true", "yes"} and not cicpp_enabled:
        if reason_out is not None:
            reason_out.append(
                f"CI environment detected (CI={os.environ.get('CI')!r}); "
                "standalone C++ executables are intentionally skipped in CI "
                "(set CICPP=1 to override)."
            )
        return None
    if not script_file:
        cwd = pathlib.Path.cwd().resolve()
        script_roots = [cwd, *cwd.parents, pathlib.Path(__file__).resolve().parents[1]]
    else:
        script_roots = [pathlib.Path(script_file).resolve().parents[3]]

    unique_roots = list(dict.fromkeys(script_roots))

    base_candidates = [
        root / candidate for root in unique_roots for candidate in relative_candidates
    ]

    candidates = list(base_candidates)
    if os.name == "nt":
        if windows_build_configs is None:
            windows_build_configs = ("Release", "RelWithDebInfo", "Debug", "MinSizeRel")
        windows_candidates = []
        for candidate in base_candidates:
            windows_candidates.extend(
                [candidate.parent / config / candidate.name for config in windows_build_configs]
            )
        candidates.extend(windows_candidates)
        candidates.extend([path.with_suffix(".exe") for path in candidates])

    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    path = shutil.which(executable_name)
    if path is None and reason_out is not None:
        searched = ", ".join(str(c) for c in candidates) if candidates else "<none>"
        reason_out.append(
            f"executable {executable_name!r} was not found on PATH and none of "
            f"the candidate build locations exist (searched: {searched}). "
            f"Build the {executable_name!r} example target with CMake and retry."
        )
    return path


def get_processor_name() -> str:
    """Returns a human-readable processor name, falling back to ``platform`` data."""
    # On Linux, ``platform.processor()`` often returns the architecture only
    # (e.g. ``x86_64``); ``/proc/cpuinfo`` provides a more descriptive name.
    try:
        with open("/proc/cpuinfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine() or "unknown"


def get_cpu_topology() -> dict[str, int | None]:
    """Returns CPU topology information.

    The returned mapping contains:

    * ``logical``: number of logical processors (threads) available, or ``None``
      if it cannot be determined.
    * ``physical_cores``: total number of physical cores across all sockets, or
      ``None`` if it cannot be determined.
    * ``sockets``: number of physical processors (sockets), or ``None`` if it
      cannot be determined.

    On Linux, ``/proc/cpuinfo`` is parsed to derive physical core and socket
    counts.  On other platforms (or when ``/proc/cpuinfo`` is unavailable), only
    the logical processor count from :func:`os.cpu_count` is reported.
    """
    logical: int | None = os.cpu_count()
    physical_cores: int | None = None
    sockets: int | None = None
    try:
        with open("/proc/cpuinfo", "r", encoding="utf-8") as f:
            # Map physical socket id -> cores per socket reported by the kernel.
            socket_cores: dict[str, int] = {}
            current_socket: str | None = None
            current_cores: int | None = None
            logical_seen = 0
            for raw in f:
                line = raw.strip()
                if not line:
                    if current_socket is not None and current_cores is not None:
                        socket_cores.setdefault(current_socket, current_cores)
                    current_socket = None
                    current_cores = None
                    continue
                key, _, value = line.partition(":")
                key = key.strip()
                value = value.strip()
                if key == "processor":
                    logical_seen += 1
                elif key == "physical id":
                    current_socket = value
                elif key == "cpu cores":
                    try:
                        current_cores = int(value)
                    except ValueError:
                        current_cores = None
            if current_socket is not None and current_cores is not None:
                socket_cores.setdefault(current_socket, current_cores)
            if logical_seen > 0:
                logical = logical_seen
            if socket_cores:
                sockets = len(socket_cores)
                physical_cores = sum(socket_cores.values())
    except OSError:
        pass
    return {"logical": logical, "physical_cores": physical_cores, "sockets": sockets}


def get_total_memory_gb() -> float | None:
    """Returns total system memory in GB, or ``None`` if it cannot be determined."""
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        if pages > 0 and page_size > 0:
            return pages * page_size / (1024**3)
    except (ValueError, OSError, AttributeError):
        pass
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    kb = int(line.split()[1])
                    return kb / (1024**2)
    except OSError:
        pass
    return None


def measure_cpp_with_example(
    executable: str | None,
    args: list[str],
    metric_pattern: re.Pattern[str],
    result_name: str,
    executable_name: str,
) -> dict | None:
    """Runs a standalone C++ benchmark executable and parses its timing output.

    Args:
        executable: Path to the C++ executable, or ``None`` if unavailable.
        args: Arguments passed to the executable (not including the executable itself).
        metric_pattern: Compiled regex pattern to match metric lines in stdout.
            Must capture the metric label in group 1 and the numeric value in group 2.
            The captured label must produce ``"average"``, ``"median"``, ``"min"``, and ``"max"``
            (case-folded) for the four required metrics, and may also produce
            ``"std"`` or ``"standard deviation"``.
        result_name: Benchmark name stored in the returned dictionary's ``name`` key.
        executable_name: Human-readable executable name used in diagnostic messages.

    Returns:
        A benchmark dictionary with keys ``name``, ``median``, ``avg``, ``min``, ``max``,
        and ``std`` if successful, otherwise ``None``.
    """
    if executable is None:
        return None
    try:
        completed = subprocess.run(
            [executable, *args], capture_output=True, text=True, check=True, timeout=300
        )
    except subprocess.CalledProcessError as e:
        print(f"{executable_name} execution failed, skipping C++ benchmark: {e.stderr.strip()}")
        return None
    except subprocess.TimeoutExpired:
        print(f"{executable_name} execution timed out, skipping C++ benchmark.")
        return None
    except OSError as e:
        print(f"Could not execute {executable_name}, skipping C++ benchmark: {e}")
        return None

    values = {}
    for line in completed.stdout.splitlines():
        match = metric_pattern.match(line)
        if match is not None:
            # C++ examples report milliseconds; benchmark table uses seconds.
            label = match.group(1).lower()
            if label in {"std", "standard deviation"}:
                label = "std"
            values[label] = float(match.group(2)) / 1e3

    if not {"average", "median", "min", "max"}.issubset(values):
        print(f"Could not parse {executable_name} output, skipping C++ benchmark.")
        return None

    return {
        "name": result_name,
        "median": values["median"],
        "avg": values["average"],
        "min": values["min"],
        "max": values["max"],
        "std": values.get("std", float("nan")),
    }


# ---------------------------------------------------------------------------
# Pattern documentation generation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _PatternDocumentation:
    """Stores the summary extracted from one C++ pattern class."""

    class_name: str
    family: str
    summary: str


def _clean_doxygen_comment(comment: str) -> str:
    """Removes Doxygen line markers."""
    lines = []
    for line in comment.splitlines():
        cleaned = re.sub(r"^\s*\* ?", "", line)
        lines.append(cleaned.rstrip())
    return "\n".join(lines).strip()


def _load_pattern_documentation(patterns_root: pathlib.Path) -> dict[str, _PatternDocumentation]:
    """Loads pattern summaries and rewrite graphs from C++ headers."""
    documentation: dict[str, _PatternDocumentation] = {}
    declaration = re.compile(r"/\*\*(.*?)\*/\s*class\s+(\w+Pattern)\b", re.DOTALL)
    for header in sorted(patterns_root.rglob("*.h")):
        relative = header.relative_to(patterns_root)
        family = relative.parent.as_posix()
        if family == ".":
            family = "core"
        source = header.read_text(encoding="utf-8")
        for match in declaration.finditer(source):
            class_name = match.group(2)
            if class_name in documentation:
                raise RuntimeError(f"Duplicate C++ documentation for pattern {class_name!r}.")
            comment = _clean_doxygen_comment(match.group(1))
            before_code, marker, code_and_after = comment.partition("@code")
            code, end_marker, _ = code_and_after.partition("@endcode")
            if not marker or not end_marker or "Before" not in code or "After" not in code:
                raise RuntimeError(
                    f"Pattern {class_name!r} must document a Before/After @code graph."
                )
            paragraphs = [part.strip() for part in before_code.split("\n\n") if part.strip()]
            if not paragraphs:
                raise RuntimeError(f"Pattern {class_name!r} has no summary.")
            summary = " ".join(paragraphs[0].split())
            documentation[class_name] = _PatternDocumentation(
                class_name=class_name, family=family, summary=summary
            )
    return documentation


def render_rst_pattern_catalog(patterns_root: str | pathlib.Path | None = None) -> str:
    """Renders the registered C++ patterns as a reST catalogue.

    The live Python registry determines which patterns appear. Summaries are
    extracted from the corresponding C++ Doxygen comments, so the catalogue
    has no separately maintained pattern list. Rewrite graphs remain in the
    linked C++ class documentation.

    Args:
        patterns_root: Optional path to the C++ pattern headers. It defaults to
            the headers located beside the installed ``onnx_light`` package.

    Returns:
        A reST ``list-table`` linking each pattern to its C++ and Python classes
        and displaying its summary.
    """
    from .onnx_core import optimization

    root = (
        pathlib.Path(patterns_root)
        if patterns_root is not None
        else pathlib.Path(__file__).resolve().parent / "onnx_extensions" / "patterns"
    )
    if not root.is_dir():
        raise FileNotFoundError(f"C++ pattern headers were not found in {root}.")
    documentation = _load_pattern_documentation(root)
    rows = []
    for pattern in optimization.standard_patterns():
        class_name = type(pattern).__name__
        if class_name not in documentation:
            raise RuntimeError(
                f"Registered pattern {pattern.name!r} has no C++ documentation for {class_name}."
            )
        if not hasattr(optimization, class_name):
            raise RuntimeError(
                f"Registered pattern {pattern.name!r} is not exposed by the public Python API."
            )
        rows.append((str(pattern.name), documentation[class_name].family, class_name))

    lines = [
        ".. list-table::",
        "    :header-rows: 1",
        "    :widths: 5 30 65",
        "    :class: sphinx-datatable pattern-catalog",
        "",
        "    * - #",
        "      - Pattern",
        "      - Summary",
    ]
    for index, (name, family, class_name) in enumerate(sorted(rows), 1):
        item = documentation[class_name]
        lines.extend(
            [
                f"    * - {index}",
                (
                    f"      - :cpp:class:`{name} "
                    f"<onnx_light::onnx_patterns::{class_name}>` (``{family}``)"
                ),
                (
                    "      - "
                    f":class:`Python <onnx_light.onnx_core.optimization.{class_name}>`"
                    f" — {item.summary}"
                ),
            ]
        )
    return "\n".join(lines) + "\n"


def render_rst_peak_memory_catalog(keys: Iterable[str] | None = None) -> str:
    """Renders the registered peak-memory functions as a reST catalogue.

    Args:
        keys: Optional dispatch-table keys to render. It defaults to the keys
            registered by the installed ``onnx_light`` package.

    Returns:
        A reST ``list-table`` containing one row per registered function.
    """
    if keys is None:
        from .onnx_core.shape_inference import peak_memory_dispatch_table_keys

        keys = peak_memory_dispatch_table_keys()

    rows: list[tuple[str, str, str]] = []
    for key in keys:
        parts = key.split(":")
        if len(parts) not in (2, 3):
            raise ValueError(f"Unexpected peak-memory dispatch key {key!r}.")
        domain, op_type = parts[:2]
        device = "CPU / default" if len(parts) == 2 else f"GPU{int(parts[2])}"
        rows.append((domain, op_type, device))

    lines = [
        ".. list-table::",
        "    :header-rows: 1",
        "    :widths: 25 30 20 25",
        "    :class: sphinx-datatable memory-peak-catalog",
        "",
        "    * - Operator",
        "      - Domain",
        "      - Device",
        "      - APIs",
    ]
    for domain, op_type, device in sorted(rows):
        lines.extend(
            [
                f"    * - **{op_type}**",
                f"      - ``{domain}``",
                f"      - {device}",
                (
                    "      - :cpp:func:`C++ <onnx_light::core::shapes::ComputePeakMemory>`"
                    " / "
                    ":func:`Python <onnx_light.onnx_core.shape_inference.compute_peak_memory>`"
                ),
            ]
        )
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Operator documentation generation
# ---------------------------------------------------------------------------

_DOMAIN_DISPLAY: dict[str, str] = {
    "": "ai.onnx (default)",
    "ai.onnx.ml": "ai.onnx.ml",
    "ai.onnx.training": "ai.onnx.training",
    "ai.onnx.preview.training": "ai.onnx.preview.training",
}


def _attr_type_display(attr_type: Any) -> str:
    """Returns a human-readable display name for an attribute type.

    Accepts an integer (as produced by ``OpSchema.Attribute.type``), an
    ``onnx_op.AttributeType`` enum value (as carried by
    ``onnx_op.AttributeParam``), or a plain string with the canonical ONNX
    attribute-type name (e.g. ``"INT"``). All are mapped to their lower-case
    display form (``"int"``, ``"int[]"``, ``"float[]"``, ...) so the rendered
    RST remains consistent across both schema sources.
    """
    # ``onnx_op.AttributeType`` exposes a ``.name`` attribute ("INTS", ...).
    if hasattr(attr_type, "name") and not isinstance(attr_type, str):
        attr_type = attr_type.name
    if isinstance(attr_type, str):
        mapping = {
            "FLOAT": "float",
            "INT": "int",
            "STRING": "string",
            "TENSOR": "tensor",
            "GRAPH": "graph",
            "FLOATS": "float[]",
            "INTS": "int[]",
            "STRINGS": "string[]",
            "TENSORS": "tensor[]",
            "GRAPHS": "graph[]",
            "SPARSE_TENSOR": "sparse_tensor",
            "TYPE_PROTO": "type_proto",
        }
        return mapping.get(attr_type, attr_type)
    try:
        return _ATTR_TYPE_NAMES.get(int(attr_type), str(attr_type))
    except (TypeError, ValueError):
        return str(attr_type)


_ATTR_TYPE_NAMES: dict[int, str] = {
    1: "float",
    2: "int",
    3: "string",
    4: "tensor",
    5: "graph",
    6: "float[]",
    7: "int[]",
    8: "string[]",
    9: "tensor[]",
    10: "graph[]",
    11: "sparse_tensor",
    13: "type_proto",
}


_MARKDOWN_LINK_RE = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")
_MARKDOWN_INLINE_CODE_RE = re.compile(r"`([^`]+)`")
# Matches pipe-delimited tokens such as ``|x|`` or ``|k|`` which RST would
# otherwise interpret as substitution references. Pipes adjacent to other
# pipes (e.g. the ``||X||`` notation) are intentionally not matched.
_PIPE_TOKEN_RE = re.compile(r"(?<!\|)\|([^|\s`]+)\|(?!\|)")
# Matches a word ending with a single ``_`` (e.g. ``nodes_``) where the
# underscore is the last character of the word. RST would otherwise treat
# such a word as an unresolved hyperlink reference. Per the upstream issue
# (``All args with nodes_ are fields``), the trailing ``_`` is stripped.
_TRAILING_UNDERSCORE_WORD_RE = re.compile(r"\b(\w*[A-Za-z0-9])_(?!\w)")
# Matches a single ``*`` not adjacent to another ``*``. Such asterisks appear
# verbatim in some ONNX op doc strings (e.g. Trilu's ``[*, N, M]``) where RST
# would otherwise parse them as inline emphasis start-strings, producing
# "Inline emphasis start-string without end-string" warnings. Double-asterisk
# bold markers (``**bold**``) are intentionally not matched.
_LONE_ASTERISK_RE = re.compile(r"(?<!\*)\*(?!\*)")
_RST_INLINE_CODE_SPLIT_RE = re.compile(r"(``[^`]*``)")
_RST_ROLE_PREFIX_RE = re.compile(r":[a-zA-Z][a-zA-Z0-9_]*:$")
_RST_CODE_BLOCK_INDENT = " " * 4
_RST_DIRECTIVE_PREFIX = ".. "
_BULLET_MARKERS = ("* ", "- ")
# Numbered list markers such as ``1)`` or ``2)`` used in some ONNX op doc
# strings (notably Loop). They are treated like bullet items so their
# indented continuation lines are not mistaken for a literal/code block.
_NUMBERED_BULLET_RE = re.compile(r"^\d+\)\s")
_ELLIPSIS = "..."


def _option_suffix(option: Any) -> str:
    """Returns a human-readable suffix for a FormalParameter option."""
    name = str(option)
    if "Optional" in name:
        return " (optional)"
    if "Variadic" in name:
        return " (variadic)"
    return ""


# Schemas built from the full ONNX library and LightOpSchema both use
# ``std::numeric_limits<int>::max()`` (``2**31 - 1``) to mean "unbounded
# variadic arity".  Matches ``OpSchema.is_infinite`` exposed by the C++
# bindings (``onnx_py/_onnxpy_lib.cc``).
_ARITY_INFINITE = 2**31 - 1


def _format_arity_max(value: int) -> str:
    """Returns a human-readable form of an arity upper bound (``∞`` if unbounded)."""
    if value >= _ARITY_INFINITE:
        return "∞"
    return str(value)


def _arity_hint(kind: str, lo: int, hi: int, declared_count: int) -> str | None:
    """Returns a one-line arity hint when *lo*/*hi* differ from *declared_count*.

    *kind* is ``"input"`` or ``"output"``.  Returns ``None`` when the arity
    matches the declared parameter count (no hint needed).
    """
    if lo == declared_count and hi == declared_count:
        return None
    return f"Between {lo} and {_format_arity_max(hi)} {kind}s."


def _domain_file_stem(domain: str) -> str:
    """Returns a safe filename stem for *domain*."""
    if domain == "":
        return "ai_onnx"
    return domain.replace(".", "_")


def _domain_title(domain: str) -> str:
    """Returns the display title for *domain*."""
    return _DOMAIN_DISPLAY.get(domain, domain)


def _strip_html(text: str) -> str:
    """Removes simple HTML tags (e.g. ``<br>``) from *text*."""
    return re.sub(r"<[^>]+>", " ", text)


def _convert_markdown_inline_code(text: str) -> str:
    """Converts single-backtick Markdown code spans in *text* into RST ``...``.

    Assumes *text* does not itself contain any pre-existing RST double-backtick
    inline code spans (callers must strip those out beforehand, e.g. via
    :data:`_RST_INLINE_CODE_SPLIT_RE`).
    """

    def replace_inline_code(match: re.Match[str]) -> str:
        code_text = match.group(1)
        # Skip already-converted RST links: `label <target>`_.
        if (
            code_text.endswith(">")
            and " <" in code_text
            and text[match.end() : match.end() + 1] == "_"
        ):
            return match.group(0)
        prefix = text[: match.start()]
        # Skip explicit RST roles such as :math:`...`.
        role_match = _RST_ROLE_PREFIX_RE.search(prefix)
        if role_match is not None:
            return match.group(0)
        # A period cannot precede an RST opening delimiter, and an opening
        # parenthesis or word character cannot follow a closing delimiter.
        # Escaped spaces separate them without changing the rendered text.
        suffix = text[match.end() : match.end() + 1]
        leading = "\\ " if prefix.endswith(".") else ""
        trailing = "\\ " if suffix.isalnum() or suffix in ("_", "(") else ""
        return f"{leading}``{code_text}``{trailing}"

    return _MARKDOWN_INLINE_CODE_RE.sub(replace_inline_code, text)


def _format_markdown_inline(text: str) -> str:
    """Converts inline Markdown constructs into RST equivalents."""
    text = _MARKDOWN_LINK_RE.sub(r"`\1 <\2>`_", text)

    # Some ONNX op doc strings already use RST-style double-backtick inline
    # code (e.g. ``"cpu"``) alongside plain Markdown single-backtick spans.
    # Leave already-converted spans untouched so they are not re-wrapped with
    # an extra layer of backticks, which produces malformed inline literals
    # such as ```"cpu"````.
    parts = _RST_INLINE_CODE_SPLIT_RE.split(text)
    for i in range(0, len(parts), 2):
        parts[i] = _convert_markdown_inline_code(parts[i])
    text = "".join(parts)

    return _strip_trailing_word_underscores(_escape_lone_asterisks(_escape_pipe_tokens(text)))


def _escape_lone_asterisks(text: str) -> str:
    """Escapes solitary ``*`` characters outside RST inline code spans.

    ONNX op doc strings occasionally include literal asterisks as wildcards
    (e.g. Trilu's ``[*, N, M]`` or Imputer's ``[*,F]``) which RST otherwise
    parses as inline emphasis start-strings. Leading bullet markers
    (``* `` at the start of a line) and tokens already wrapped in
    ``...`` inline code are left untouched.
    """
    parts = _RST_INLINE_CODE_SPLIT_RE.split(text)
    for i in range(0, len(parts), 2):
        segment = parts[i]
        if i == 0:
            lstripped = segment.lstrip()
            ws_len = len(segment) - len(lstripped)
            if lstripped.startswith("* "):
                parts[i] = segment[: ws_len + 2] + _LONE_ASTERISK_RE.sub(
                    r"\\*", segment[ws_len + 2 :]
                )
                continue
        parts[i] = _LONE_ASTERISK_RE.sub(r"\\*", segment)
    return "".join(parts)


def _strip_trailing_word_underscores(text: str) -> str:
    """Strips trailing ``_`` from words outside RST inline code spans.

    RST interprets a word terminated by a single ``_`` (e.g. ``nodes_``) as a
    hyperlink reference. ONNX TreeEnsemble docs use such constructs (e.g.
    "All args with nodes_ are fields"), which break Sphinx parsing. Tokens
    already wrapped in ``...`` inline code are left untouched.
    """
    parts = _RST_INLINE_CODE_SPLIT_RE.split(text)
    for i in range(0, len(parts), 2):
        parts[i] = _TRAILING_UNDERSCORE_WORD_RE.sub(r"\1", parts[i])
    return "".join(parts)


def _escape_pipe_tokens(text: str) -> str:
    """Wraps ``|x|`` style tokens in inline code to avoid RST substitution refs.

    Tokens already inside double-backtick inline code spans are left untouched.
    """
    parts = _RST_INLINE_CODE_SPLIT_RE.split(text)
    for i in range(0, len(parts), 2):
        parts[i] = _PIPE_TOKEN_RE.sub(r"``|\1|``", parts[i])
    return "".join(parts)


def _format_doc(doc: str, indent: int = 0) -> str:
    """Formats a raw doc-string for inclusion in RST output."""
    if not doc:
        return ""
    # Remove HTML tags that appear in some ONNX doc strings.
    doc = _strip_html(doc)
    # ONNX op docstrings come from C++ raw string literals and typically have a
    # uniform leading indentation on every content line. Normalizing it avoids
    # spurious literal blocks in the rendered Sphinx output.
    doc = textwrap.dedent(doc)
    raw_lines = doc.strip().splitlines()

    lines: list[str] = []
    in_fenced_code = False
    # Track the indentation of the most recent bullet item to detect when
    # a bullet list ends and a new block starts (RST requires a blank line there).
    last_bullet_indent: int | None = None
    # Column where the most recent bullet item's text content starts (i.e.
    # indent of the marker plus the marker width). This is the canonical
    # indentation for continuation paragraphs of that bullet.
    last_bullet_content_indent: int = 0
    # Track whether we are inside an auto-generated ``.. code-block:: text``
    # directive started because the source contained an indented block.
    in_auto_code_block = False
    auto_code_base_indent = 0
    # Track whether we are inside a nested ``.. code-block:: text`` directive
    # emitted for a deeply-indented block within a bullet item (see Loop op).
    in_bullet_code_block = False
    bullet_code_base_indent = 0
    bullet_code_prefix = ""

    def end_auto_code_block() -> None:
        nonlocal in_auto_code_block, auto_code_base_indent
        if in_auto_code_block:
            if lines and lines[-1] != "":
                lines.append("")
            in_auto_code_block = False
            auto_code_base_indent = 0

    def end_bullet_code_block() -> None:
        nonlocal in_bullet_code_block, bullet_code_base_indent, bullet_code_prefix
        if in_bullet_code_block:
            if lines and lines[-1] != "":
                lines.append("")
            in_bullet_code_block = False
            bullet_code_base_indent = 0
            bullet_code_prefix = ""

    for line in raw_lines:
        stripped = line.strip()
        if stripped.startswith("```"):
            end_auto_code_block()
            end_bullet_code_block()
            if not in_fenced_code:
                # RST expects a blank line before a directive such as ``.. code-block::``.
                if lines and lines[-1] != "":
                    lines.append("")
                language = stripped[3:].strip()
                lines.append(f".. code-block:: {language}".rstrip())
                lines.append("")
                in_fenced_code = True
            else:
                lines.append("")
                in_fenced_code = False
            last_bullet_indent = None
            continue

        if in_fenced_code:
            lines.append(f"{_RST_CODE_BLOCK_INDENT}{line}")
            continue

        if not stripped:
            # A blank line in the source already terminates the bullet list,
            # but is preserved verbatim inside an auto-code-block since RST
            # treats blank lines inside an indented directive content as part
            # of that content.
            end_bullet_code_block()
            last_bullet_indent = None
            lines.append("")
            continue

        cur_indent = len(line) - len(line.lstrip())
        numbered_match = _NUMBERED_BULLET_RE.match(stripped)
        is_bullet = stripped.startswith(_BULLET_MARKERS) or bool(numbered_match)

        if is_bullet:
            end_auto_code_block()
            end_bullet_code_block()
            # RST requires a blank line before a bullet list when it follows a
            # paragraph, and whenever the bullet indentation changes (entering
            # a nested sub-list, or closing one back to the outer level).
            # Without it, docutils treats the bullet markers as plain text and
            # emits "Unexpected indentation" warnings on continuation lines.
            needs_blank = last_bullet_indent is None or cur_indent != last_bullet_indent
            if needs_blank and lines and lines[-1] != "":
                lines.append("")
            last_bullet_indent = cur_indent
            # Compute the column at which the bullet item's text content starts
            # so continuation paragraphs aligned with that column are recognised
            # as plain text rather than treated as deeply-indented pseudo-code.
            if numbered_match:
                marker_width = len(numbered_match.group(0))
            else:
                marker_width = 2  # "* " or "- "
            last_bullet_content_indent = cur_indent + marker_width
            lines.append(_format_markdown_inline(line))
            continue

        # Continuation of a bullet item: indented more than the bullet marker.
        if last_bullet_indent is not None and cur_indent > last_bullet_indent:
            bullet_content_indent = last_bullet_content_indent
            # A continuation indented well past the bullet's text column is
            # almost always pseudo-code (see the Loop operator). Wrap it in a
            # nested ``.. code-block:: text`` directive so docutils does not
            # emit "Unexpected indentation" / "Block quote ends without a
            # blank line" warnings.
            if cur_indent > bullet_content_indent:
                if not in_bullet_code_block:
                    if lines and lines[-1] != "":
                        lines.append("")
                    indent_prefix = " " * bullet_content_indent
                    lines.append(f"{indent_prefix}.. code-block:: text")
                    lines.append("")
                    in_bullet_code_block = True
                    bullet_code_base_indent = cur_indent
                    bullet_code_prefix = indent_prefix + _RST_CODE_BLOCK_INDENT
                relative_line = (
                    line[bullet_code_base_indent:]
                    if cur_indent >= bullet_code_base_indent
                    else line.lstrip()
                )
                lines.append(f"{bullet_code_prefix}{relative_line}")
                continue
            end_bullet_code_block()
            lines.append(_format_markdown_inline(line))
            continue

        # End any pending bullet list before processing the current line.
        if last_bullet_indent is not None:
            end_bullet_code_block()
            if not lines or lines[-1] != "":
                lines.append("")
            last_bullet_indent = None

        # Indented text outside fenced code, bullets, and bullet continuations
        # is wrapped in a ``.. code-block:: text`` directive so that Sphinx
        # renders it as preformatted output instead of trying to parse it.
        if cur_indent > 0:
            if not in_auto_code_block:
                if lines and lines[-1] != "":
                    lines.append("")
                lines.append(".. code-block:: text")
                lines.append("")
                in_auto_code_block = True
                auto_code_base_indent = cur_indent
            relative_line = (
                line[auto_code_base_indent:]
                if cur_indent >= auto_code_base_indent
                else line.lstrip()
            )
            lines.append(f"{_RST_CODE_BLOCK_INDENT}{relative_line}")
            continue

        # Regular paragraph line: terminate any auto-code-block first.
        end_auto_code_block()
        lines.append(_format_markdown_inline(line))

    end_auto_code_block()
    end_bullet_code_block()

    prefix = " " * indent
    return "\n".join(prefix + line for line in lines)


def _schema_to_rst(schema: Any) -> str:
    """Renders a single ``LightOpSchema`` as an RST section."""
    lines: list[str] = []

    # Section header
    title = f"**{schema.name}**-{schema.since_version}"
    lines.append(title)
    lines.append("~" * len(title))
    lines.append("")

    if schema.deprecated:
        lines.append(".. warning::")
        lines.append("   This operator is **deprecated**.")
        lines.append("")

    # Documentation string
    if schema.doc:
        lines.append(_format_doc(schema.doc))
        lines.append("")

    # Inputs
    if schema.inputs:
        lines.append("**Inputs**")
        lines.append("")
        for inp in schema.inputs:
            suffix = _option_suffix(inp.option)
            lines.append(f"- **{inp.name}** (*{inp.type_str}*){suffix}: {inp.description}")
        lines.append("")

    # Outputs
    if schema.outputs:
        lines.append("**Outputs**")
        lines.append("")
        hint = _arity_hint(
            "output",
            getattr(schema, "min_output", len(schema.outputs)),
            getattr(schema, "max_output", len(schema.outputs)),
            len(schema.outputs),
        )
        if hint:
            lines.append(hint)
            lines.append("")
        for out in schema.outputs:
            suffix = _option_suffix(out.option)
            lines.append(f"- **{out.name}** (*{out.type_str}*){suffix}: {out.description}")
        lines.append("")

    # Attributes
    if schema.attributes:
        lines.append("**Attributes**")
        lines.append("")
        for attr_name in sorted(schema.attributes):
            attr = schema.attributes[attr_name]
            type_name = _attr_type_display(attr.type)
            lines.append(f"- **{attr_name}** (*{type_name}*): {attr.description}")
        lines.append("")

    # Type constraints
    if schema.type_constraints:
        lines.append("**Type Constraints**")
        lines.append("")
        for tc in schema.type_constraints:
            allowed = ", ".join(sorted(tc.allowed_type_strs))
            lines.append(f"- **{tc.type_param_str}**: {tc.description}")
            lines.append(f"  Allowed types: {allowed}.")
        lines.append("")

    return "\n".join(lines)


def _schema_section_lines(schema: Any) -> list[str]:
    """Returns RST lines for the body of a schema.

    Covers doc string, inputs, outputs, attributes, and type constraints.
    """
    lines: list[str] = []

    if schema.doc:
        lines.append(_format_doc(schema.doc))
        lines.append("")

    if schema.inputs:
        lines.append("**Inputs**")
        lines.append("")
        for inp in schema.inputs:
            suffix = _option_suffix(inp.option)
            _append_operator_field(
                lines, f"**{inp.name}** (*{inp.type_str}*){suffix}", inp.description
            )
        lines.append("")

    if schema.outputs:
        lines.append("**Outputs**")
        lines.append("")
        hint = _arity_hint(
            "output",
            getattr(schema, "min_output", len(schema.outputs)),
            getattr(schema, "max_output", len(schema.outputs)),
            len(schema.outputs),
        )
        if hint:
            lines.append(hint)
            lines.append("")
        for out in schema.outputs:
            suffix = _option_suffix(out.option)
            _append_operator_field(
                lines, f"**{out.name}** (*{out.type_str}*){suffix}", out.description
            )
        lines.append("")

    if schema.attributes:
        lines.append("**Attributes**")
        lines.append("")
        for attr_name in sorted(schema.attributes):
            attr = schema.attributes[attr_name]
            type_name = _attr_type_display(attr.type)
            _append_operator_field(lines, f"**{attr_name}** (*{type_name}*)", attr.description)
        lines.append("")

    if schema.type_constraints:
        lines.append("**Type Constraints**")
        lines.append("")
        for tc in schema.type_constraints:
            allowed = ", ".join(sorted(tc.allowed_type_strs))
            _append_operator_field(lines, f"**{tc.type_param_str}**", tc.description)
            lines.append(f"  Allowed types: {allowed}.")
        lines.append("")

    return lines


def _append_operator_field(lines: list[str], label: str, description: str) -> None:
    """Appends one bullet field and formats multiline descriptions for RST lists."""
    formatted = _format_doc(description, indent=2)
    formatted_lines = formatted.splitlines()
    if not formatted_lines:
        lines.append(f"- {label}")
        return

    first = formatted_lines[0].lstrip()
    if len(formatted_lines) == 1 and not first.startswith(_RST_DIRECTIVE_PREFIX):
        lines.append(f"- {label}: {first}")
        return

    lines.append(f"- {label}:")
    lines.extend(formatted_lines)


_BACKEND_TEST_CASES_CACHE: dict[str, Any] | None = None


def _load_backend_test_cases() -> dict[str, Any]:
    """Returns the dictionary of backend test cases, collected at most once."""
    global _BACKEND_TEST_CASES_CACHE
    if _BACKEND_TEST_CASES_CACHE is None:
        from .onnx_lib.backend.test.case.base import collect_test_case

        _BACKEND_TEST_CASES_CACHE = collect_test_case()
    return _BACKEND_TEST_CASES_CACHE


def _format_example_array(arr: Any) -> str:
    """Returns a compact textual representation of a numpy array for examples."""
    import numpy as np

    if isinstance(arr, list):
        if not arr:
            return "[]"
        lines = ["["]
        for i, value in enumerate(arr):
            formatted = _format_example_array(value).splitlines()
            lines.append(f"  [{i}] {formatted[0]}")
            lines.extend(f"      {line}" for line in formatted[1:])
        lines.append("]")
        return "\n".join(lines)
    return np.array2string(np.asarray(arr), threshold=64, max_line_width=80, separator=", ")


def _format_example_value_info(arr: Any) -> str:
    """Returns a compact shape/dtype summary for an example value."""
    import numpy as np

    if isinstance(arr, list):
        if not arr:
            return "sequence(len=0)"
        first = arr[0]
        if isinstance(first, np.ndarray):
            return (
                f"sequence(len={len(arr)}), "
                f"element_shape={tuple(int(d) for d in first.shape)}, "
                f"element_dtype={first.dtype}"
            )
        return f"sequence(len={len(arr)})"
    arr = np.asarray(arr)
    return f"shape={tuple(int(d) for d in arr.shape)}, dtype={arr.dtype}"


def _format_example_attribute(attr: Any) -> str:
    """Returns ``name = value`` for an ``AttributeProto`` in a compact form."""
    from .onnx import AttributeProto

    t = int(attr.type)
    name = attr.name
    if t == int(AttributeProto.INT):
        return f"{name} = {int(attr.i)}"
    if t == int(AttributeProto.FLOAT):
        return f"{name} = {float(attr.f)}"
    if t == int(AttributeProto.STRING):
        value = attr.s.decode("utf-8")
        return f'{name} = "{value}"'
    if t == int(AttributeProto.INTS):
        return f"{name} = {list(attr.ints)}"
    if t == int(AttributeProto.FLOATS):
        return f"{name} = {[float(v) for v in attr.floats]}"
    if t == int(AttributeProto.STRINGS):

        def _to_text(s: Any) -> str:
            if isinstance(s, (bytes, bytearray)):
                return s.decode("utf-8", "replace")
            return str(s)

        return f"{name} = {[_to_text(s) for s in attr.strings]}"
    if t == int(AttributeProto.GRAPH):
        return f"{name} = <subgraph>"
    if t == int(AttributeProto.GRAPHS):
        return f"{name} = <subgraphs>"
    if t == int(AttributeProto.TENSOR):
        return f"{name} = <tensor>"
    if t == int(AttributeProto.TENSORS):
        return f"{name} = <tensors>"
    return f"{name} = <attribute type {t}>"


def _examples_section_lines(schema: Any, domain: str) -> list[str]:
    """Returns RST lines for an "Examples" section sourced from backend tests.

    Looks up backend test cases that target this operator at exactly its
    ``since_version`` (so latest and past version pages each get the examples
    that apply to them) and renders their input/output tensors as a
    ``.. code-block:: text`` block.  When no backend test exists for the
    operator/opset, an empty list is returned and no section is emitted.
    """
    from .onnx_lib.backend.test.case.base import get_test_cases_for_op

    all_tests = _load_backend_test_cases()
    if not all_tests:
        return []

    # ``LightOpSchema`` reports the canonical ONNX domain ``'ai.onnx'`` while
    # ``NodeProto.domain`` / ``OpsetIdProto.domain`` use the empty string for
    # the default opset.  Normalize so the lookup actually finds tests.
    lookup_domain = "" if domain in ("", "ai.onnx") else domain

    matches = get_test_cases_for_op(
        schema.name,
        opset_version=int(schema.since_version),
        domain=lookup_domain,
        test_cases=all_tests,
    )
    if not matches:
        return []

    lines: list[str] = ["Examples", "--------", ""]
    for name in sorted(matches):
        tc = matches[name]
        model = tc.model
        data_sets = tc.data_sets or []
        lines.append(f"**{name}**")
        lines.append("")

        # Find the (first) node in the model that matches this operator.
        target_node = None
        if model is not None:
            for node in model.graph.node:
                if node.op_type == schema.name and node.domain == lookup_domain:
                    target_node = node
                    break

        if target_node is not None:
            lines.append(".. code-block:: text")
            lines.append("")
            lines.append("    Node:")
            op_type = target_node.op_type
            if target_node.domain:
                op_type = f"{target_node.domain}.{op_type}"

            def _fmt_name(n: Any) -> str:
                s = str(n)
                return s if s != "" else '""'

            input_list = ", ".join(_fmt_name(n) for n in target_node.input)
            output_list = ", ".join(_fmt_name(n) for n in target_node.output)
            lines.append(f"      {op_type}({input_list}) -> ({output_list})")
            if len(target_node.attribute) > 0:
                lines.append("      Attributes:")
                for attr in target_node.attribute:
                    lines.append(f"        {_format_example_attribute(attr)}")
            lines.append("")

        for ds_index, (inputs, outputs) in enumerate(data_sets):
            if len(data_sets) > 1:
                lines.append(".. code-block:: text")
                lines.append("")
                lines.append(f"    Data set {ds_index}:")
                lines.append("")
            else:
                lines.append(".. code-block:: text")
                lines.append("")

            input_names = (
                [n for n in target_node.input if n != ""] if target_node is not None else []
            )
            output_names = (
                [n for n in target_node.output if n != ""] if target_node is not None else []
            )

            lines.append("    Inputs:")
            for i, arr in enumerate(inputs):
                label = input_names[i] if i < len(input_names) else f"input_{i}"
                formatted = _format_example_array(arr)
                lines.append(f"      {label}: {_format_example_value_info(arr)}")
                for ln in formatted.splitlines():
                    lines.append(f"        {ln}")
            lines.append("")
            lines.append("    Outputs:")
            for i, arr in enumerate(outputs):
                label = output_names[i] if i < len(output_names) else f"output_{i}"
                formatted = _format_example_array(arr)
                lines.append(f"      {label}: {_format_example_value_info(arr)}")
                for ln in formatted.splitlines():
                    lines.append(f"        {ln}")
            lines.append("")
        tc.unload()

    return lines


def _previous_version_schema(
    schema: Any, domain: str, all_schemas_with_history: list[Any]
) -> Any | None:
    """Returns the most recent schema strictly older than *schema* for the same
    operator/domain, or ``None`` if *schema* is the earliest known version."""
    older = sorted(
        [
            h
            for h in all_schemas_with_history
            if h.domain == domain
            and h.name == schema.name
            and h.since_version < schema.since_version
        ],
        key=lambda x: x.since_version,
    )
    return older[-1] if older else None


def _differences_section_lines(prev_schema: Any, current_schema: Any) -> list[str]:
    """Returns RST lines for a "Differences with previous version" section.

    Uses :func:`onnx_light.tools.schema_diff.compare_schemas` to
    produce a structured diff between *prev_schema* and *current_schema*.
    """
    # Local import to avoid a hard dependency on the C-extension at import
    # time of this module (the schema diff module pulls _onnxpy).
    from .tools.schema_diff import compare_schemas

    diff = compare_schemas(prev_schema, current_schema)
    title = f"Differences with previous version ({prev_schema.since_version})"
    lines: list[str] = [title, "-" * len(title), ""]
    lines.append(diff.to_rst())
    lines.append("")
    return lines


def _operator_page_rst(schema: Any, domain: str, all_schemas_with_history: list[Any]) -> str:
    """Returns full RST content for a single operator page (latest version)."""
    stem = _domain_file_stem(domain)
    lines: list[str] = []

    # Anchor label so cross-references from the domain summary table work
    lines.append(f".. _op_{stem}_{schema.name}:")
    lines.append("")

    title = schema.name
    lines.append(title)
    lines.append("=" * len(title))
    lines.append("")

    if schema.deprecated:
        lines.append(".. warning::")
        lines.append("   This operator is **deprecated**.")
        lines.append("")

    domain_display = domain if domain else "ai.onnx"
    lines.append(f"- **Domain**: ``{domain_display}``")
    lines.append(f"- **Since version**: {schema.since_version}")
    lines.append("")

    lines.extend(_schema_section_lines(schema))

    # Examples sourced from the backend test cases, when available.
    lines.extend(_examples_section_lines(schema, domain))

    # Diff section against the immediately previous opset version, if any.
    prev = _previous_version_schema(schema, domain, all_schemas_with_history)
    if prev is not None:
        lines.extend(_differences_section_lines(prev, schema))

    # Version history with links to individual past-version pages
    history = sorted(
        [s for s in all_schemas_with_history if s.domain == domain and s.name == schema.name],
        key=lambda x: x.since_version,
        reverse=True,
    )
    older = [h for h in history if h.since_version != schema.since_version]
    if older:
        lines.append("Version History")
        lines.append("---------------")
        lines.append("")
        for old in older:
            lines.append(
                f"- :doc:`Version {old.since_version} <{schema.name}-{old.since_version}>`"
            )
        lines.append("")

    return "\n".join(lines)


def _operator_version_page_rst(
    schema: Any,
    domain: str,
    latest_schema: Any,
    all_schemas_with_history: list[Any] | None = None,
) -> str:
    """Returns full RST content for a past-version page of an operator.

    Args:
        schema: The historical ``LightOpSchema`` for this specific version.
        domain: The operator domain string.
        latest_schema: The current (latest) ``LightOpSchema`` for the same
            operator, used to generate a back-link to the latest version page.
        all_schemas_with_history: Full history of schemas used to locate the
            immediately previous version for the diff section.  When omitted
            (or when *schema* is the earliest known version), no diff section
            is emitted.

    Returns:
        RST content as a string.
    """
    stem = _domain_file_stem(domain)
    lines: list[str] = []

    # Hide past-version pages from the search index.  They remain reachable
    # via direct links from the latest-version page and from the hidden
    # toctree on the domain page.
    lines.append(":nosearch:")
    lines.append("")

    anchor = f"op_{stem}_{schema.name}-{schema.since_version}"
    lines.append(f".. _{anchor}:")
    lines.append("")

    title = f"{schema.name} - version {schema.since_version}"
    lines.append(title)
    lines.append("=" * len(title))
    lines.append("")

    lines.append(
        f"This page documents version **{schema.since_version}** of operator "
        f"**{schema.name}**. "
        f"See :doc:`{schema.name}` for the latest version "
        f"(since version {latest_schema.since_version})."
    )
    lines.append("")

    if schema.deprecated:
        lines.append(".. warning::")
        lines.append("   This operator is **deprecated**.")
        lines.append("")

    domain_display = domain if domain else "ai.onnx"
    lines.append(f"- **Domain**: ``{domain_display}``")
    lines.append(f"- **Since version**: {schema.since_version}")
    lines.append("")

    lines.extend(_schema_section_lines(schema))

    # Examples sourced from the backend test cases, when available.
    lines.extend(_examples_section_lines(schema, domain))

    # Diff section against the immediately previous opset version, if any.
    if all_schemas_with_history is not None:
        prev = _previous_version_schema(schema, domain, all_schemas_with_history)
        if prev is not None:
            lines.extend(_differences_section_lines(prev, schema))

    return "\n".join(lines)


def _domain_page_rst(domain: str, schemas: list[Any], all_schemas_with_history: list[Any]) -> str:
    """Returns RST content for a single domain overview page.

    Args:
        domain: The operator domain string.
        schemas: Latest-version schemas for this domain.
        all_schemas_with_history: All schemas including historical versions,
            used to add past-version pages to the toctree.

    Returns:
        RST content as a string.
    """
    title = _domain_title(domain)
    lines: list[str] = []
    lines.append(title)
    lines.append("=" * len(title))
    lines.append("")

    domain_display = domain if domain else "ai.onnx"
    lines.append(f"This page lists all operators in the **{domain_display}** domain.")
    lines.append("")

    sorted_schemas = sorted(schemas, key=lambda s: s.name)
    stem = _domain_file_stem(domain)

    # Build a mapping from operator name -> sorted list of past versions
    past_versions: dict[str, list[Any]] = {}
    for s in sorted_schemas:
        older = sorted(
            [
                h
                for h in all_schemas_with_history
                if h.domain == domain and h.name == s.name and h.since_version != s.since_version
            ],
            key=lambda x: x.since_version,
        )
        if older:
            past_versions[s.name] = older

    # Hidden toctree so Sphinx picks up the individual operator pages
    # (latest versions first, then historical versions sorted by name then version)
    lines.append(".. toctree::")
    lines.append("   :hidden:")
    lines.append("")
    for s in sorted_schemas:
        lines.append(f"   {stem}/{s.name}")
    for s in sorted_schemas:
        for old in past_versions.get(s.name, []):
            lines.append(f"   {stem}/{s.name}-{old.since_version}")
    lines.append("")

    # Summary table with links to individual operator pages.
    # The ``sphinx-datatable`` class enables sorting and a search box in
    # the rendered HTML output via the ``sphinx_datatables`` extension.
    lines.append(".. list-table::")
    lines.append("   :header-rows: 1")
    lines.append("   :widths: 30 10 10 50")
    lines.append("   :class: sphinx-datatable")
    lines.append("")
    lines.append("   * - Operator")
    lines.append("     - Since version")
    lines.append("     - Deprecated")
    lines.append("     - Short description")
    for s in sorted_schemas:
        first_line = _short_description(s.doc)
        deprecated = "Yes" if s.deprecated else "No"
        lines.append(f"   * - :ref:`{s.name} <op_{stem}_{s.name}>`")
        lines.append(f"     - {s.since_version}")
        lines.append(f"     - {deprecated}")
        lines.append(f"     - {first_line}")
    lines.append("")

    return "\n".join(lines)


def _index_page_rst() -> str:
    """Returns RST content for the operators/index.rst page."""
    lines: list[str] = []
    lines.append(".. _l-onnx-operators:")
    lines.append("")
    lines.append("ByOp")
    lines.append("====")
    lines.append("")
    lines.append(".. toctree::")
    lines.append("   :maxdepth: 1")
    lines.append("")
    lines.append("   domains")
    lines.append("   patterns")
    lines.append("   memory_peak")
    lines.append("")

    return "\n".join(lines)


def _memory_peak_page_rst() -> str:
    """Returns RST content for the peak-memory catalogue."""
    lines: list[str] = []
    lines.append(".. _l-api-memory-peak-catalog:")
    lines.append("")
    lines.append("MemoryPeak")
    lines.append("==========")
    lines.append("")
    lines.append(
        "This table lists the peak-memory functions registered by the installed "
        "``onnx_light`` package."
    )
    lines.append("")
    lines.append(render_rst_peak_memory_catalog().rstrip())
    lines.append("")

    return "\n".join(lines)


def _domains_page_rst(domains: list[str]) -> str:
    """Returns RST content for the operator domain catalogue."""
    lines: list[str] = []
    lines.append("Domains")
    lines.append("=======")
    lines.append("")
    lines.append(
        "This section lists all ONNX operators grouped by domain.  "
        "Each domain page shows the latest version of every operator "
        "together with its inputs, outputs, attributes and type constraints."
    )
    lines.append("")
    lines.append(".. toctree::")
    lines.append("   :maxdepth: 1")
    lines.append("")
    for domain in sorted(domains):
        stem = _domain_file_stem(domain)
        lines.append(f"   {stem}")
    lines.append("")

    return "\n".join(lines)


def _patterns_page_rst() -> str:
    """Returns RST content for the pattern catalogue."""
    lines: list[str] = []
    lines.append(".. _l-api-pattern-catalog:")
    lines.append("")
    lines.append("Patterns")
    lines.append("========")
    lines.append("")
    lines.append(
        "This table is generated from the patterns registered by the installed "
        "``onnx_light`` package. Summaries come from the C++ Doxygen comments; "
        "follow the C++ class links to see the rewrite graphs."
    )
    lines.append("")
    lines.append(render_rst_pattern_catalog().rstrip())
    lines.append("")

    return "\n".join(lines)


def _short_description(doc: str, max_len: int = 80) -> str:
    """Returns a one-line summary with HTML/backticks removed and optional truncation."""
    if not doc:
        return ""
    first_line = doc.strip().splitlines()[0]
    first_line = _strip_html(first_line).strip().replace("`", "")
    if len(first_line) > max_len:
        first_line = first_line[: max_len - len(_ELLIPSIS)] + _ELLIPSIS
    return first_line


def _load_light_schemas() -> tuple[list[Any], list[Any]]:
    """Loads operator schemas from the onnx_op C extension (LightOpSchema).

    Returns ``(latest_schemas, schemas_with_history)`` where each entry is a
    :class:`types.SimpleNamespace` exposing the same attributes used by the
    rest of this module: ``name``, ``domain``, ``since_version``, ``doc``,
    ``inputs`` (each with ``name``, ``type_str``, ``option``, ``description``),
    ``outputs`` (same shape), ``attributes`` (mapping of attribute name to a
    :class:`types.SimpleNamespace` with ``name``, ``description``, ``type``
    (an ``onnx_op.AttributeType`` enum value),
    ``required`` and ``default_value_repr``; built from the lightweight
    ``AttributeParam`` records carried by ``LightOpSchema``, and empty when no
    attributes have been declared for the schema), ``type_constraints`` (each
    with ``type_param_str``, ``allowed_type_strs`` as plain strings, and
    ``description``), ``min_output``/``max_output`` (output arity bounds; both
    default to ``len(outputs)``) and ``deprecated`` (whether this versioned
    operator is marked deprecated).
    """
    from .onnx_op import GetAllOnnxOpSchemasWithHistory, ToTypeString  # type: ignore[attr-defined]

    raw_schemas = GetAllOnnxOpSchemasWithHistory()

    def _adapt_attr(a: Any) -> Any:
        return SimpleNamespace(
            name=a.name,
            description=a.description,
            type=a.type,
            required=a.required,
            default_value_repr=a.default_value_repr,
        )

    def _adapt(s: Any) -> Any:
        inputs = [
            SimpleNamespace(
                name=p.name, type_str=p.type, option="Single", description=p.description
            )
            for p in s.inputs
        ]
        outputs = [
            SimpleNamespace(
                name=p.name, type_str=p.type, option="Single", description=p.description
            )
            for p in s.outputs
        ]
        type_constraints = [
            SimpleNamespace(
                type_param_str=t.type_param_str,
                allowed_type_strs=[ToTypeString(x) for x in t.allowed_type_strs],
                description=t.description,
            )
            for t in s.type_constraints
        ]
        attributes = {a.name: _adapt_attr(a) for a in s.attributes}
        return SimpleNamespace(
            name=s.name,
            domain=s.domain,
            since_version=s.since_version,
            doc=s.doc,
            inputs=inputs,
            outputs=outputs,
            attributes=attributes,
            type_constraints=type_constraints,
            min_output=s.min_output,
            max_output=s.max_output,
            deprecated=s.deprecated,
        )

    schemas_with_history = [_adapt(s) for s in raw_schemas]
    latest: dict[tuple[str, str], Any] = {}
    for s in schemas_with_history:
        key = (s.domain, s.name)
        if key not in latest or s.since_version > latest[key].since_version:
            latest[key] = s
    return list(latest.values()), schemas_with_history


def generate_operators_doc(
    output_dir: str, progress_callback: Callable[[str], None] | None = None
) -> None:
    """Generates operator RST pages into *output_dir*.

    Reads all ONNX operator schemas from the lightweight ``onnx_op`` C
    extension (``LightOpSchema``) and writes one RST file per domain plus a
    top-level ``index.rst`` toctree with separate domain, pattern and peak-memory
    catalogues.

    Args:
        output_dir: Directory where the generated ``.rst`` files are written.
            It is created if it does not already exist.
        progress_callback: Optional callback receiving progress messages while
            pages are generated.
    """

    def _report(message: str) -> None:
        if progress_callback is not None:
            progress_callback(message)

    os.makedirs(output_dir, exist_ok=True)

    skipped = 0
    written = 0

    def _write_if_missing(path: str, content_factory: Callable[[], str]) -> None:
        """Writes *content_factory()* to *path* if the file does not already exist."""
        nonlocal skipped, written
        if os.path.exists(path):
            skipped += 1
            return
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(content_factory())
        written += 1

    schemas, schemas_with_history = _load_light_schemas()
    assert schemas, "No schema detected."

    # Group latest schemas by domain
    by_domain: dict[str, list[Any]] = {}
    for s in schemas:
        by_domain.setdefault(s.domain, []).append(s)

    domains = list(by_domain.items())
    _report(f"Generating operator pages for {len(domains)} domain(s).")

    for domain_index, (domain, domain_schemas) in enumerate(domains, start=1):
        _report(
            f"[{domain_index}/{len(domains)}] Generating domain "
            f"{_domain_title(domain)!r} ({len(domain_schemas)} operators)."
        )
        stem = _domain_file_stem(domain)
        path = os.path.join(output_dir, f"{stem}.rst")

        def _make_domain_page(
            domain: str = domain, domain_schemas: list[Any] = domain_schemas
        ) -> str:
            return _domain_page_rst(domain, domain_schemas, schemas_with_history)

        _write_if_missing(path, _make_domain_page)

        # Build latest-version lookup for this domain
        latest_by_name: dict[str, Any] = {s.name: s for s in domain_schemas}

        # Write one RST page per operator inside a per-domain subdirectory
        op_dir = os.path.join(output_dir, stem)
        os.makedirs(op_dir, exist_ok=True)
        for s in domain_schemas:
            op_path = os.path.join(op_dir, f"{s.name}.rst")

            def _make_operator_page(s: Any = s, domain: str = domain) -> str:
                return _operator_page_rst(s, domain, schemas_with_history)

            _write_if_missing(op_path, _make_operator_page)

        # Write one RST page per past version of every operator
        for s in domain_schemas:
            older = [
                h
                for h in schemas_with_history
                if h.domain == domain and h.name == s.name and h.since_version != s.since_version
            ]
            for old in older:
                ver_path = os.path.join(op_dir, f"{s.name}-{old.since_version}.rst")
                latest = latest_by_name[s.name]

                def _make_version_page(
                    old: Any = old, domain: str = domain, latest: Any = latest
                ) -> str:
                    return _operator_version_page_rst(old, domain, latest, schemas_with_history)

                _write_if_missing(ver_path, _make_version_page)

    # Refresh the index and catalogues while preserving existing operator pages.
    _report("Writing operators index page.")
    for filename, content in (
        ("index.rst", _index_page_rst()),
        ("domains.rst", _domains_page_rst(list(by_domain.keys()))),
        ("patterns.rst", _patterns_page_rst()),
        ("memory_peak.rst", _memory_peak_page_rst()),
    ):
        catalogue_path = pathlib.Path(output_dir, filename)
        if catalogue_path.exists() and catalogue_path.read_text(encoding="utf-8") == content:
            skipped += 1
        else:
            catalogue_path.write_text(content, encoding="utf-8")
            written += 1
    _report(
        f"Finished generating operator pages "
        f"({written} written, {skipped} skipped because already present)."
    )


# ---------------------------------------------------------------------------
# Shape-inference coverage report (for the documentation page driving
# :ref:`l-design-inference-coverage`). Moved from
# ``onnx_light/backend/inference_coverage.py``.
# ---------------------------------------------------------------------------


from . import onnx as onnxl  # noqa: E402
from .onnx_core.shape_inference import infer_shapes_model  # noqa: E402
from .tools import pretty_onnx  # noqa: E402

# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------


@dataclass
class ValueShape:
    """Shape / element type of a single tensor value (input, intermediate or
    output) in a backend test model.

    A shape entry is ``None`` when the corresponding ``ValueInfoProto`` has no
    type set (so the value is opaque to shape inference). Dimensions are
    encoded as either ``int`` (``dim_value``), ``str`` (``dim_param``) or
    ``None`` (unknown dimension).
    """

    elem_type: int | None
    """ONNX ``TensorProto.DataType`` enum value, or ``None`` when the value
    has no tensor type."""

    shape: list[int | str | None] | None
    """One entry per dimension or ``None`` when the value has no tensor
    shape set."""


@dataclass
class ValueComparison:
    """Per-value comparison of expected vs computed shape."""

    name: str
    """Name of the value (graph input, ``value_info`` or graph output)."""

    role: str
    """``"input"``, ``"value_info"`` or ``"output"``."""

    expected: ValueShape | None
    """Shape recorded in the original test model, or ``None`` when the value
    has no expected shape (for instance an intermediate without a
    ``value_info`` entry)."""

    computed: ValueShape | None
    """Shape produced by :func:`infer_shapes_model`, or ``None`` when shape
    inference produced no entry for that value."""

    @property
    def match(self) -> bool:
        """Returns whether ``expected`` and ``computed`` agree.

        A value with no expected shape (``expected is None``) is considered to
        match by convention so that intermediate values without a
        ``value_info`` entry do not flag the case as failing. Otherwise both
        the element type and the shape must be equal.
        """
        if self.expected is None:
            return True
        if self.computed is None:
            return False
        if self.expected.elem_type != self.computed.elem_type:
            return False
        if self.expected.shape is None and self.computed.shape is None:
            return True
        if self.expected.shape is None or self.computed.shape is None:
            return False
        return list(self.expected.shape) == list(self.computed.shape)


@dataclass
class InferenceCaseReport:
    """Shape-inference outcome for one ``"inference"``-tagged test case."""

    name: str
    """Name of the backend test case (e.g.
    ``"test_cc_shape_inference_add_concat_reshape"``)."""

    model_str: str
    """Compact text rendering of the *original* model (with its expected
    ``value_info`` annotations), produced by
    :func:`~onnx_light.tools.pretty_print.pretty_onnx`."""

    error: str | None
    """Error message raised by :func:`infer_shapes_model`, or ``None`` when
    shape inference succeeded."""

    comparisons: list[ValueComparison] = field(default_factory=list)
    """One :class:`ValueComparison` per input, intermediate (``value_info``)
    and output value of the model. Empty when ``error`` is set."""

    @property
    def ok(self) -> bool:
        """``True`` when shape inference completed and every comparison
        matches."""
        if self.error is not None:
            return False
        return all(c.match for c in self.comparisons)


@dataclass
class InferenceCoverageReport:
    """Aggregates :class:`InferenceCaseReport` for every collected case."""

    cases: list[InferenceCaseReport] = field(default_factory=list)

    @property
    def total(self) -> int:
        return len(self.cases)

    @property
    def passed(self) -> int:
        return sum(1 for c in self.cases if c.ok)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _extract_value_shape(value_info) -> ValueShape | None:
    """Extracts a :class:`ValueShape` from a ``ValueInfoProto``.

    Returns ``None`` when the value has no type at all.
    """
    if not value_info.has_type():
        return None
    type_proto = value_info.type
    if not type_proto.has_tensor_type():
        # Non-tensor types (sequence, map, optional, sparse...) are not
        # part of the reports rendered on the doc page; we only record the
        # element type if we can.
        return ValueShape(elem_type=None, shape=None)
    tt = type_proto.tensor_type
    elem_type = int(tt.elem_type) if tt.elem_type else None
    if not tt.has_shape():
        return ValueShape(elem_type=elem_type, shape=None)
    dims: list[int | str | None] = []
    for dim in tt.shape.dim:
        if dim.has_dim_value():
            dims.append(int(dim.dim_value))
        elif dim.has_dim_param() and dim.dim_param:
            dims.append(str(dim.dim_param))
        else:
            dims.append(None)
    return ValueShape(elem_type=elem_type, shape=dims)


def _clone_model(model: onnxl.ModelProto) -> onnxl.ModelProto:
    """Returns a fresh :class:`onnxl.ModelProto` parsed from ``model``'s
    serialized form. The onnx-light proto classes do not support
    ``copy.deepcopy``."""
    clone = onnxl.ModelProto()
    clone.ParseFromString(model.SerializeToString())
    return clone


def _strip_value_info(model: onnxl.ModelProto) -> None:
    """Clears every ``graph.value_info`` entry in place.

    This mirrors what the C++ shape-inference tests do: shape inference must
    recover the intermediate shapes from scratch instead of taking them from
    the model's recorded ``value_info``.
    """
    del model.graph.value_info[:]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def _iter_inference_cases() -> Iterable[TestCase]:
    from .onnx_lib.backend.test.case import collect_test_case

    cases = collect_test_case()
    for name in sorted(cases):
        tc = cases[name]
        if tc.tag.name == "INFERENCE":
            yield tc


def compute_inference_coverage(unload: bool = True) -> InferenceCoverageReport:
    """Computes the shape-inference report for every ``"inference"`` case.

    For every case, the model is deep-cloned, its ``graph.value_info`` is
    cleared, and :func:`infer_shapes_model` (from ``onnx_shapes``) is run on
    the clone. The report contrasts the *expected* shapes from the original
    model with the *computed* shapes from the inferred clone.

    :param unload: Releases each native-backed case after processing it.
        Defaults to ``True``.
    """
    report = InferenceCoverageReport()

    for tc in _iter_inference_cases():
        original = tc.model
        if original is None:  # pragma: no cover - defensive
            if unload:
                tc.unload()
            continue
        try:
            model_str = pretty_onnx(original)
        except Exception as exc:  # pragma: no cover - defensive only
            model_str = f"pretty_onnx failed: {exc}"

        # Snapshot expected shapes from the original (untouched) model so
        # that we can compare them against the shapes produced by shape
        # inference on the stripped clone.
        expected_inputs = {vi.name: _extract_value_shape(vi) for vi in original.graph.input}
        expected_value_info = {
            vi.name: _extract_value_shape(vi) for vi in original.graph.value_info
        }
        expected_outputs = {vi.name: _extract_value_shape(vi) for vi in original.graph.output}

        clone = _clone_model(original)
        _strip_value_info(clone)
        error: str | None = None
        try:
            infer_shapes_model(clone)
        except Exception as exc:  # capture shape-inference failures
            error = str(exc)

        comparisons: list[ValueComparison] = []
        if error is None:
            computed_inputs = {vi.name: _extract_value_shape(vi) for vi in clone.graph.input}
            computed_value_info = {
                vi.name: _extract_value_shape(vi) for vi in clone.graph.value_info
            }
            computed_outputs = {vi.name: _extract_value_shape(vi) for vi in clone.graph.output}

            for name, expected in expected_inputs.items():
                comparisons.append(
                    ValueComparison(
                        name=name,
                        role="input",
                        expected=expected,
                        computed=computed_inputs.get(name),
                    )
                )
            for name, expected in expected_value_info.items():
                comparisons.append(
                    ValueComparison(
                        name=name,
                        role="value_info",
                        expected=expected,
                        computed=computed_value_info.get(name),
                    )
                )
            for name, expected in expected_outputs.items():
                comparisons.append(
                    ValueComparison(
                        name=name,
                        role="output",
                        expected=expected,
                        computed=computed_outputs.get(name),
                    )
                )

        report.cases.append(
            InferenceCaseReport(
                name=tc.name, model_str=model_str, error=error, comparisons=comparisons
            )
        )
        if unload:
            tc.unload()

    return report


# ---------------------------------------------------------------------------
# Rendering helpers (used by the documentation page)
# ---------------------------------------------------------------------------


def _format_shape(shape: ValueShape | None) -> str:
    if shape is None:
        return "—"
    if shape.elem_type is None:
        elem = "?"
    else:
        try:
            elem = onnxl.TensorProto.DataType(shape.elem_type).name
        except Exception:  # pragma: no cover - defensive
            elem = str(shape.elem_type)
    if shape.shape is None:
        dims = "?"
    elif not shape.shape:
        dims = "[]"
    else:
        dims = "[" + ", ".join("?" if d is None else str(d) for d in shape.shape) + "]"
    return f"{elem}{dims}"


def _format_match(comparison: ValueComparison) -> str:
    role = "green" if comparison.match else "red"
    text = "yes" if comparison.match else "no"
    return f":{role}:`{text}`"


def render_rst_summary(report: InferenceCoverageReport) -> str:
    """Renders a one-row summary as a reST ``list-table``."""
    lines = [
        ".. list-table::",
        "    :header-rows: 1",
        "    :widths: 40 20 20 20",
        "",
        "    * - Scenario",
        "      - Passed",
        "      - Total",
        "      - Pass rate",
        "    * - onnx_shapes shape inference",
        f"      - {report.passed}",
        f"      - {report.total}",
        f"      - {(100.0 * report.passed / report.total if report.total else 0.0):.1f}%",
    ]
    return "\n".join(lines) + "\n"


def render_rst_case(case: InferenceCaseReport) -> str:
    """Renders one test case as a reST section.

    The section contains:

    * a ``.. code-block:: text`` block rendering the original model via
      :func:`~onnx_light.tools.pretty_print.pretty_onnx`;
    * either an error admonition (when shape inference raised) or a
      ``list-table`` contrasting expected and computed shapes for every
      input, intermediate and output value.
    """
    title = f"``{case.name}``"
    lines: list[str] = [title, "+" * len(title), ""]

    # Compact text rendering produced by ``pretty_onnx``.
    lines.append(".. code-block:: text")
    lines.append("")
    for ml in case.model_str.splitlines():
        lines.append(f"    {ml}" if ml else "")
    lines.append("")

    if case.error is not None:
        lines.append(".. warning::")
        lines.append("")
        lines.append("    Shape inference raised:")
        lines.append("")
        lines.append("    .. code-block:: text")
        lines.append("")
        for el in case.error.splitlines() or [""]:
            lines.append(f"        {el}")
        lines.append("")
        return "\n".join(lines) + "\n"

    lines.append(".. list-table::")
    lines.append("    :header-rows: 1")
    lines.append("    :widths: 25 15 25 25 10")
    lines.append("")
    lines.append("    * - Name")
    lines.append("      - Role")
    lines.append("      - Expected")
    lines.append("      - Computed")
    lines.append("      - Match")
    for cmp in case.comparisons:
        lines.append(f"    * - ``{cmp.name}``")
        lines.append(f"      - {cmp.role}")
        lines.append(f"      - {_format_shape(cmp.expected)}")
        lines.append(f"      - {_format_shape(cmp.computed)}")
        lines.append(f"      - {_format_match(cmp)}")
    lines.append("")
    return "\n".join(lines) + "\n"


def render_rst_report(report: InferenceCoverageReport) -> str:
    """Renders every collected case back-to-back."""
    parts = [render_rst_case(c) for c in report.cases]
    return "\n".join(parts)

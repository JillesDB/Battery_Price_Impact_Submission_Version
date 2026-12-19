"""
pipeline_utils.py — shared helpers for the --hard-rerun / --no-hard-rerun flag.

Each pipeline stage writes a `_stage_params.json` sidecar next to its
intermediate outputs. When invoked with `--no-hard-rerun`, the stage checks:

  1. that all expected intermediate files exist, and
  2. that the sidecar's recorded params match the params it would use now.

If both hold, the stage skips the expensive compute and jumps straight to
figure / post-processing emission. Otherwise it falls through to the full
compute (with a warning if the user asked for skip-mode but couldn't get it).

The sidecar is params-only, not file hashes: cheap, git-friendly, and enough
to catch the common mistake of reusing intermediates from a different
`n_clusters`, `scenario`, `zone`, or `tag`.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

SIDECAR_NAME = "_stage_params.json"


def add_hard_rerun_flag(parser) -> None:
    """Attach the shared --hard-rerun / --no-hard-rerun boolean pair.

    Default is True (full recompute), matching legacy behaviour. Callers read
    the resolved value from `args.hard_rerun`.
    """
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--hard-rerun",
        dest="hard_rerun",
        action="store_true",
        help="Recompute intermediates from scratch (default).",
    )
    group.add_argument(
        "--no-hard-rerun",
        dest="hard_rerun",
        action="store_false",
        help="Reuse existing intermediates if params match; only regenerate "
             "figures / post-processing outputs.",
    )
    parser.set_defaults(hard_rerun=True)


def write_stage_params(
    sidecar_dir: Path,
    params: dict[str, Any],
    name: str = SIDECAR_NAME,
) -> Path:
    """Write the params sidecar to `sidecar_dir / name`.

    `name` defaults to the canonical `_stage_params.json`. Callers doing a
    targeted single-cluster rerun pass `_stage_params_c{NN}.json` to keep the
    baseline snapshot for the other clusters intact.
    """
    sidecar_dir.mkdir(parents=True, exist_ok=True)
    path = sidecar_dir / name
    path.write_text(json.dumps(_normalize(params), indent=2, sort_keys=True))
    return path


def stage_params_match(sidecar_dir: Path, expected: dict[str, Any]) -> bool:
    """Return True iff the sidecar exists and all expected keys/values match.

    Extra keys in the sidecar are ignored — the check is one-sided so that
    older sidecars remain forward-compatible as long as the params the
    current run cares about are present and equal.
    """
    path = sidecar_dir / SIDECAR_NAME
    if not path.exists():
        return False
    try:
        recorded = json.loads(path.read_text())
    except (json.JSONDecodeError, OSError):
        return False
    exp = _normalize(expected)
    for k, v in exp.items():
        if recorded.get(k) != v:
            return False
    return True


def can_skip_compute(
    sidecar_dir: Path,
    expected_params: dict[str, Any],
    required_files: list[Path],
) -> tuple[bool, str]:
    """Return (skip, reason). `skip=True` iff all files exist AND sidecar matches."""
    missing = [str(p) for p in required_files if not p.exists()]
    if missing:
        return False, f"missing intermediates: {missing[:3]}{'...' if len(missing) > 3 else ''}"
    if not stage_params_match(sidecar_dir, expected_params):
        return False, "sidecar params missing or mismatched"
    return True, "reusing intermediates"


def _normalize(params: dict[str, Any]) -> dict[str, Any]:
    """Coerce params into JSON-comparable form (Paths → str, tuples → lists)."""
    out: dict[str, Any] = {}
    for k, v in params.items():
        if isinstance(v, Path):
            out[k] = str(v)
        elif isinstance(v, tuple):
            out[k] = list(v)
        elif isinstance(v, (list, dict, str, int, float, bool)) or v is None:
            out[k] = v
        else:
            out[k] = str(v)
    return out

"""P5 mid-run self-check (T+24h fallback).

Idempotent local script. The "self-checking" cron at T+24h runs this
after pulling whatever per-run validation.json files exist on instance 2.
The script can also be invoked manually:

    python scripts/p5_midrun_selfcheck.py

It produces *identical* output to the cron path, given identical local
input files.

Decision tree:

  reports/p5_midrun_status.md already has `## Verdict:`
      → VERDICT_ALREADY_WRITTEN. Exit 0 silently. (Idempotency.)

  Any validation.json has status != PASS
      → write reports/p5_midrun_intervention_needed.md
        (prominent flag the user must read before any further P5 action).
        INTERVENTION_NEEDED. Exit 0.

  All 3 validation.json present and all PASS
      → invoke scripts/p5_midrun_check.main() to compute the verdict
        (CONTINUE_FULL_SWEEP / ADJUST_RANGE_THEN_CONTINUE / HALT).
        Print the verdict to stdout; reports/p5_midrun_status.md is
        written by the inner check.

  0 to 2 validation.json present
      → STILL_WAITING_{n}_OF_3. Exit 0. The cron caller decides whether
        to reschedule.

stdout values (one line, machine-readable):
  VERDICT_ALREADY_WRITTEN
  STILL_WAITING_0_OF_3
  STILL_WAITING_1_OF_3
  STILL_WAITING_2_OF_3
  INTERVENTION_NEEDED
  CONTINUE_FULL_SWEEP
  ADJUST_RANGE_THEN_CONTINUE
  HALT

Manual workflow if the cron didn't fire:
  1. Pull artifacts/p5_calibration/eps{1,8,16}/validation.json from
     instance 2 to the same local paths (scp / tnr scp / chunked b64
     via MCP — whichever transport works at the time).
  2. Run `python scripts/p5_midrun_selfcheck.py`.
  3. The verdict (or "still waiting" status) is printed to stdout and
     written to reports/p5_midrun_status.md (or
     reports/p5_midrun_intervention_needed.md on FAIL).
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

REQUIRED_EPS = (1, 8, 16)
STATUS_PATH = Path("reports/p5_midrun_status.md")
INTERVENTION_PATH = Path("reports/p5_midrun_intervention_needed.md")


def _validation_path(eps: int) -> Path:
    return Path("artifacts/p5_calibration") / f"eps{eps}" / "validation.json"


def _verdict_already_written() -> bool:
    if not STATUS_PATH.exists():
        return False
    txt = STATUS_PATH.read_text()
    return "## Verdict:" in txt and any(
        v in txt for v in (
            "**CONTINUE_FULL_SWEEP**",
            "**ADJUST_RANGE_THEN_CONTINUE**",
            "**HALT**",
        )
    )


def _read_validation(eps: int) -> dict | None:
    p = _validation_path(eps)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text())
    except json.JSONDecodeError as exc:
        return {"_corrupt": True, "_error": str(exc), "_path": str(p)}


def _write_intervention(failures: dict[int, dict]) -> None:
    INTERVENTION_PATH.parent.mkdir(exist_ok=True)
    lines = [
        "# P5 INTERVENTION NEEDED",
        "",
        f"_Generated: {datetime.now(timezone.utc).isoformat()}_",
        "",
        "**Read this file before any further P5 action.**",
        "",
        "One or more Phase A per-run validators returned `status != PASS`.",
        "The mid-run check has NOT computed a sweep verdict because the",
        "calibration curve cannot be trusted while any input is FAIL.",
        "",
        "## Failed runs",
        "",
    ]
    for eps, v in failures.items():
        if v is None:
            continue
        lines.append(f"### ε = {eps}")
        lines.append("")
        if v.get("_corrupt"):
            lines.append(
                f"- validation.json is corrupt: `{v['_error']}` "
                f"(path: `{v['_path']}`)"
            )
            lines.append("")
            continue
        lines.append(f"- status: `{v.get('status', '?')}`")
        for name, c in v.get("checks", {}).items():
            mark = "PASS" if c.get("ok") else "**FAIL**"
            val = c.get("value")
            val_repr = "" if val is None else f" (value={val})"
            lines.append(f"- check `{name}`: {mark}{val_repr}")
        lines.append("")

    lines += [
        "## Required next action",
        "",
        "1. Read the failing run's logs on instance 2:",
        "   `/tmp/p5_eps{N}.log` and `artifacts/p5_calibration/eps{N}/results.json`.",
        "2. Identify the root cause:",
        "   - control AUC out of [0.45, 0.55] → calibration corpus contamination "
        "or canary leakage.",
        "   - canary NLL not lower than baseline → fine-tune didn't move the model "
        "(noise too large for ε at this corpus size, or LR misconfigured).",
        "   - non-monotonic within run → optimizer instability; try smaller LR or "
        "more steps.",
        "   - NaNs → bf16 underflow on the small canary set; switch to fp32 logits "
        "for the canary forward pass.",
        "3. Re-run the failing fine-tune. Do NOT continue to Phase B until all 3 "
        "Phase A validators are PASS.",
        "4. Re-run `python scripts/p5_midrun_selfcheck.py` (or wait for the cron) "
        "to recompute the verdict.",
        "",
    ]
    INTERVENTION_PATH.write_text("\n".join(lines))


def main() -> int:
    if _verdict_already_written():
        print("VERDICT_ALREADY_WRITTEN")
        return 0

    runs = {eps: _read_validation(eps) for eps in REQUIRED_EPS}
    present = {e: v for e, v in runs.items() if v is not None}
    n_present = len(present)

    # Detect any failure (either status != PASS or corrupt JSON)
    failures = {
        e: v for e, v in present.items()
        if v.get("_corrupt") or v.get("status") != "PASS"
    }

    if failures:
        _write_intervention(failures)
        print("INTERVENTION_NEEDED")
        return 0

    if n_present < 3:
        print(f"STILL_WAITING_{n_present}_OF_3")
        return 0

    # All 3 present + all PASS — defer to the inner check.
    sys.path.insert(0, str(Path(__file__).parent))
    from p5_midrun_check import main as inner_main  # noqa: E402

    rc = inner_main()
    return rc


if __name__ == "__main__":
    sys.exit(main())

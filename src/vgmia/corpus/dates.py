"""Date utilities. All ISO 8601 / UTC."""
from __future__ import annotations

from datetime import date, datetime, timezone


def parse_iso(s: str) -> datetime:
    """Parse an ISO 8601 datetime; coerce naive datetimes to UTC.

    Accepts plain dates ('2024-04-01') and full timestamps with optional
    'Z' suffix.
    """
    s = s.strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    if len(s) == 10:  # YYYY-MM-DD
        s = s + "T00:00:00+00:00"
    dt = datetime.fromisoformat(s)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def to_iso(dt: datetime | date) -> str:
    """Canonical ISO 8601 UTC representation, suffix 'Z'."""
    if isinstance(dt, datetime):
        dt = dt.astimezone(timezone.utc)
        return dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    return dt.strftime("%Y-%m-%dT00:00:00Z")


def in_buffer(created_at: str, buffer_start: str, buffer_end: str) -> bool:
    """True if created_at falls in the half-open buffer window.

    Used as a sanity check after the corpus is built — no doc should land
    in this window because per-domain filters exclude it upstream.
    """
    dt = parse_iso(created_at)
    return parse_iso(buffer_start) <= dt < parse_iso(buffer_end)

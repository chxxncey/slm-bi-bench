"""Backend-enforced Role-Based Access Control (RBAC) and query audit logging.

Single owner of:
- Loading user roles and authorised locations from DuckDB.
- Resolving and validating requested restaurant locations against user permissions.
- Writing structured JSONL audit records for allowed and denied requests.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal
from pydantic import BaseModel

from src.database import DEFAULT_DB_PATH, get_connection

DEFAULT_AUDIT_LOG = Path("results/raw/audit.jsonl")

LOCATION_ALIASES: dict[str, str] = {
    "loc_soho": "LOC_SOHO",
    "soho": "LOC_SOHO",
    "soho kitchen": "LOC_SOHO",
    "loc_shoreditch": "LOC_SHOREDITCH",
    "shoreditch": "LOC_SHOREDITCH",
    "shoreditch bistro": "LOC_SHOREDITCH",
    "loc_camden": "LOC_CAMDEN",
    "camden": "LOC_CAMDEN",
    "camden grill": "LOC_CAMDEN",
}


class AuthorizationError(PermissionError):
    """Raised when a user attempts to access data outside their authorised scope."""


class UserContext(BaseModel):
    user_id: str
    role: Literal["director", "manager"]
    authorised_locations: tuple[str, ...]


class AuditEvent(BaseModel):
    timestamp: str
    user_id: str
    role: str
    action: str
    requested_locations: list[str] | None
    effective_locations: list[str]
    status: Literal["allowed", "denied"]
    detail: str = ""


class AuditLogger:
    """Append-only JSONL audit logger for analytical and SQL queries."""

    def __init__(self, log_path: Path | str | None = DEFAULT_AUDIT_LOG) -> None:
        self.log_path = Path(log_path) if log_path is not None else None

    def log(self, event: AuditEvent) -> None:
        if self.log_path is None:
            return
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as fh:
            fh.write(event.model_dump_json() + "\n")


def normalise_location_id(
    location: str,
    location_aliases: dict[str, str] | None = None,
) -> str:
    """Resolve a canonical location_id or restaurant name to its canonical ID."""
    aliases = location_aliases if location_aliases is not None else LOCATION_ALIASES
    key = " ".join(location.strip().lower().split())
    if key not in aliases:
        raise ValueError(f"Unknown restaurant location: {location!r}")
    return aliases[key]


def load_user_context(
    user_id: str,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> UserContext:
    """Load user role and authorised locations from DuckDB permissions table."""
    with get_connection(db_path, read_only=True) as conn:
        row = conn.execute(
            "SELECT user_id, role, authorised_locations FROM permissions WHERE user_id = ?",
            [user_id],
        ).fetchone()
    if row is None:
        raise AuthorizationError(f"Unknown user_id: {user_id!r}")
    return UserContext(
        user_id=str(row[0]),
        role=row[1],
        authorised_locations=tuple(row[2]),
    )


def resolve_authorised_locations(
    user: UserContext,
    requested_locations: list[str] | None = None,
    *,
    action: str = "query",
    min_locations: int = 1,
    audit_logger: AuditLogger | None = None,
    location_aliases: dict[str, str] | None = None,
) -> list[str]:
    """Validate requested locations against user.authorised_locations and log audit event."""
    now = datetime.now(timezone.utc).isoformat()
    allowed_set = set(user.authorised_locations)

    if requested_locations is None or len(requested_locations) == 0:
        effective = list(user.authorised_locations)
        if len(effective) < min_locations:
            detail = (
                f"Role '{user.role}' ({user.user_id}) only has access to {len(effective)} "
                f"location(s); '{action}' requires at least {min_locations}."
            )
            if audit_logger is not None:
                audit_logger.log(
                    AuditEvent(
                        timestamp=now,
                        user_id=user.user_id,
                        role=user.role,
                        action=action,
                        requested_locations=requested_locations,
                        effective_locations=[],
                        status="denied",
                        detail=detail,
                    )
                )
            raise AuthorizationError(detail)

        if audit_logger is not None:
            audit_logger.log(
                AuditEvent(
                    timestamp=now,
                    user_id=user.user_id,
                    role=user.role,
                    action=action,
                    requested_locations=requested_locations,
                    effective_locations=effective,
                    status="allowed",
                )
            )
        return effective

    canonical_requested = [
        normalise_location_id(loc, location_aliases=location_aliases)
        for loc in requested_locations
    ]
    unauthorised = [loc for loc in canonical_requested if loc not in allowed_set]
    if unauthorised:
        detail = (
            f"User '{user.user_id}' (role={user.role}) is not authorised to access: "
            f"{', '.join(unauthorised)}"
        )
        if audit_logger is not None:
            audit_logger.log(
                AuditEvent(
                    timestamp=now,
                    user_id=user.user_id,
                    role=user.role,
                    action=action,
                    requested_locations=canonical_requested,
                    effective_locations=[],
                    status="denied",
                    detail=detail,
                )
            )
        raise AuthorizationError(detail)

    effective = list(dict.fromkeys(canonical_requested))
    if len(effective) < min_locations:
        detail = f"Action '{action}' requires at least {min_locations} distinct authorised locations."
        if audit_logger is not None:
            audit_logger.log(
                AuditEvent(
                    timestamp=now,
                    user_id=user.user_id,
                    role=user.role,
                    action=action,
                    requested_locations=canonical_requested,
                    effective_locations=[],
                    status="denied",
                    detail=detail,
                )
            )
        raise AuthorizationError(detail)

    if audit_logger is not None:
        audit_logger.log(
            AuditEvent(
                timestamp=now,
                user_id=user.user_id,
                role=user.role,
                action=action,
                requested_locations=canonical_requested,
                effective_locations=effective,
                status="allowed",
            )
        )
    return effective


def check_sql_location_scope(
    user: UserContext,
    sql: str,
    *,
    audit_logger: AuditLogger | None = None,
    location_aliases: dict[str, str] | None = None,
) -> None:
    """Reject SQL referencing forbidden location literals for non-director users (defense-in-depth)."""
    if user.role == "director":
        return
    aliases = location_aliases if location_aliases is not None else LOCATION_ALIASES
    lowered = sql.lower()
    allowed = set(user.authorised_locations)
    for alias, loc_id in aliases.items():
        if loc_id not in allowed and alias in lowered:
            detail = f"SQL references unauthorised location '{loc_id}' for user '{user.user_id}'."
            if audit_logger is not None:
                audit_logger.log(
                    AuditEvent(
                        timestamp=datetime.now(timezone.utc).isoformat(),
                        user_id=user.user_id,
                        role=user.role,
                        action="text_to_sql",
                        requested_locations=[loc_id],
                        effective_locations=[],
                        status="denied",
                        detail=detail,
                    )
                )
            raise AuthorizationError(detail)

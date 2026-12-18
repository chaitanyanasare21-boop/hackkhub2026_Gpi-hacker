"""Authentication & RBAC: OIDC JWT verification with a dev-mode bearer shortcut.

Roles (ascending): viewer < analyst < admin.
  viewer  : read datasets, predictions, evaluation, simulation
  analyst : + create AL runs, propose rounds, upload observations
  admin   : + read audit log, access unpublished datasets regardless of ACL

Dev mode (VCELL_DEV_AUTH=true) accepts ``Authorization: Bearer dev:<role>:<subject>``
and defaults to an anonymous viewer when no header is sent, so the demo UI works out of
the box. With dev mode off, a JWT signed by the OIDC issuer is required (JWKS validated).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Callable

import jwt
from fastapi import Depends, HTTPException, Request, status

from .config import ROLE_RANK, get_settings

ROLE_NAMES = ("viewer", "analyst", "admin")
PERMISSIONS: dict[str, list[str]] = {
    "viewer": ["read"],
    "analyst": ["read", "al:write"],
    "admin": ["read", "al:write", "audit:read", "dataset:admin"],
}


@dataclass(frozen=True)
class Principal:
    subject: str
    role: str
    auth_mode: str  # "dev" | "oidc"
    claims: dict[str, Any] = field(default_factory=dict)

    def has_role(self, required: str) -> bool:
        return ROLE_RANK.__dict__[self.role] >= ROLE_RANK.__dict__[required]


def permissions_for(role: str) -> list[str]:
    return list(PERMISSIONS.get(role, []))


def _unauthorized(detail: str) -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail=detail,
        headers={"WWW-Authenticate": "Bearer"},
    )


def _parse_dev_token(token: str) -> Principal:
    parts = token.split(":", 2)
    if len(parts) < 2 or parts[0] != "dev":
        raise _unauthorized("dev token must look like 'dev:<role>:<subject>'")
    role = parts[1].strip().lower()
    subject = parts[2].strip() if len(parts) > 2 and parts[2].strip() else "dev-user"
    if role not in ROLE_NAMES:
        raise _unauthorized(f"unknown role {role!r}; expected viewer, analyst or admin")
    return Principal(subject=subject, role=role, auth_mode="dev")


@lru_cache(maxsize=4)
def _jwks_client(url: str):
    return jwt.PyJWKClient(url)


def _extract_roles(claims: dict[str, Any]) -> list[str]:
    candidates: list[str] = []
    for key in ("roles", "role"):
        val = claims.get(key)
        if isinstance(val, str):
            candidates.append(val)
        elif isinstance(val, (list, tuple)):
            candidates.extend(str(v) for v in val)
    realm = claims.get("realm_access")
    if isinstance(realm, dict) and isinstance(realm.get("roles"), list):
        candidates.extend(str(v) for v in realm["roles"])
    client_roles = claims.get("resource_access")
    if isinstance(client_roles, dict):
        for entry in client_roles.values():
            if isinstance(entry, dict) and isinstance(entry.get("roles"), list):
                candidates.extend(str(v) for v in entry["roles"])
    return [c.lower() for c in candidates]


def _verify_oidc_token(token: str, settings: Any | None = None) -> Principal:
    settings = settings or get_settings()
    jwks_url = settings.oidc_jwks_url or (
        settings.oidc_issuer.rstrip("/") + "/.well-known/jwks.json" if settings.oidc_issuer else ""
    )
    if not jwks_url:
        raise HTTPException(status_code=503, detail="OIDC is not configured on this server")
    try:
        signing_key = _jwks_client(jwks_url).get_signing_key_from_jwt(token)
        claims = jwt.decode(
            token,
            signing_key.key,
            algorithms=["RS256", "ES256"],
            audience=settings.oidc_audience,
            issuer=settings.oidc_issuer or None,
            options={"verify_iss": bool(settings.oidc_issuer)},
        )
    except jwt.ExpiredSignatureError as exc:
        raise _unauthorized("token expired") from exc
    except jwt.PyJWTError as exc:
        raise _unauthorized(f"invalid token: {exc}") from exc
    roles = _extract_roles(claims)
    known = [r for r in roles if r in ROLE_NAMES]
    role = max(known, key=lambda r: ROLE_RANK.__dict__[r]) if known else "viewer"
    subject = str(claims.get("sub") or claims.get("email") or "unknown")
    return Principal(subject=subject, role=role, auth_mode="oidc", claims=dict(claims))


def get_current_principal(request: Request) -> Principal:
    state_settings = getattr(request.app.state, "settings", None)
    settings = state_settings or get_settings()
    header = request.headers.get("authorization") or request.headers.get("Authorization")
    if settings.dev_auth:
        if not header:
            return Principal(subject="dev-anonymous", role="viewer", auth_mode="dev")
        scheme, _, token = header.partition(" ")
        if scheme.lower() != "bearer" or not token:
            raise _unauthorized("expected 'Authorization: Bearer <token>'")
        if token.startswith("dev:"):
            return _parse_dev_token(token)
        return _verify_oidc_token(token, settings)
    if not header:
        raise _unauthorized("missing bearer token")
    scheme, _, token = header.partition(" ")
    if scheme.lower() != "bearer" or not token:
        raise _unauthorized("expected 'Authorization: Bearer <token>'")
    return _verify_oidc_token(token, settings)


def require_role(min_role: str) -> Callable[..., Principal]:
    def dependency(principal: Principal = Depends(get_current_principal)) -> Principal:
        if not principal.has_role(min_role):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"role {min_role!r} or higher required (current: {principal.role!r})",
            )
        return principal

    return dependency


def can_access_dataset(principal: Principal, acl: dict[str, Any]) -> bool:
    if acl.get("published", True):
        return True
    if principal.role == "admin":
        return True
    return principal.subject in set(acl.get("acl_subjects", []))


def enforce_dataset_access(principal: Principal, acl: dict[str, Any], dataset_id: str) -> None:
    if not can_access_dataset(principal, acl):
        # 404-style messaging avoids leaking existence of unpublished screens
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"access denied to unpublished dataset {dataset_id!r}",
        )

"""Password hashing (scrypt), JWT access tokens and role checks."""

from __future__ import annotations

import base64
import hashlib
import hmac
import secrets
from datetime import UTC, datetime, timedelta
from functools import lru_cache

import jwt
from fastapi import Depends, HTTPException, Request, status
from fastapi.security import OAuth2PasswordBearer

from proofcell.api.db import User
from proofcell.core.config import get_settings
from proofcell.core.exceptions import ConfigError
from proofcell.core.logger import get_logger

ROLES = ("auditor", "reviewer", "admin")
_N, _R, _P = 2**14, 8, 1
bearer = OAuth2PasswordBearer(tokenUrl="/api/v1/auth/token")
log = get_logger("api.auth")


def hash_password(password: str) -> str:
    if len(password) < 10:
        raise ValueError("Use at least 10 characters")
    salt = secrets.token_bytes(16)
    key = hashlib.scrypt(password.encode(), salt=salt, n=_N, r=_R, p=_P)
    return f"scrypt${_N}${_R}${_P}${base64.b64encode(salt).decode()}${base64.b64encode(key).decode()}"


def check_password(password: str, stored: str) -> bool:
    try:
        _, n, r, p, salt, key = stored.split("$")
        got = hashlib.scrypt(password.encode(), salt=base64.b64decode(salt), n=int(n), r=int(r), p=int(p))
        return hmac.compare_digest(got, base64.b64decode(key))
    except (ValueError, TypeError):
        return False


@lru_cache(maxsize=1)
def _dummy_hash() -> str:
    return hash_password(secrets.token_urlsafe(16))


def authenticate(user: User | None, password: str) -> bool:
    """Same amount of work for an unknown email, so response time does not reveal who has an account."""
    ok = check_password(password, user.password_hash if user else _dummy_hash())
    return ok and user is not None


@lru_cache(maxsize=1)
def jwt_secret() -> str:
    s = get_settings()
    secret = s.api.jwt_secret.get_secret_value()
    if len(secret) >= 32:
        return secret
    if s.app_env == "production" or secret:
        raise ConfigError("Set PROOFCELL_API__JWT_SECRET to a random string of at least 32 characters")
    log.warning("No JWT secret configured: using a random one, so tokens end when the server restarts")
    return secrets.token_urlsafe(48)


def create_token(user: User) -> tuple[str, int]:
    minutes = get_settings().api.token_minutes
    now = datetime.now(UTC)
    claims = {"sub": user.user_id, "role": user.role, "iat": now, "exp": now + timedelta(minutes=minutes)}
    return jwt.encode(claims, jwt_secret(), algorithm="HS256"), minutes * 60


def current_user(request: Request, token: str = Depends(bearer)) -> User:
    denied = HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid or expired token", {"WWW-Authenticate": "Bearer"})
    try:
        claims = jwt.decode(token, jwt_secret(), algorithms=["HS256"], options={"require": ["exp", "sub"]})
    except jwt.PyJWTError as exc:
        raise denied from exc
    with request.app.state.sessions() as db:
        user = db.get(User, claims["sub"])  # role is read from the database, so a demotion applies at once
    if user is None:
        raise denied
    return user


def require(*roles: str):
    def check(user: User = Depends(current_user)) -> User:
        if user.role not in roles:
            raise HTTPException(status.HTTP_403_FORBIDDEN, f"This action needs one of these roles: {', '.join(roles)}")
        return user
    return check

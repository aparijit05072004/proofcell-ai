from __future__ import annotations

import time
from collections import defaultdict, deque

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.security import OAuth2PasswordRequestForm
from sqlalchemy import select

from proofcell.api.auth import authenticate, create_token, current_user
from proofcell.api.db import User, record_event
from proofcell.api.schemas import Token

router = APIRouter(prefix="/auth", tags=["auth"])
WINDOW_S, MAX_FAILURES = 300, 8
_failures: dict[str, deque[float]] = defaultdict(deque)


def _throttle(key: str) -> deque[float]:
    q, now = _failures[key], time.monotonic()
    while q and now - q[0] > WINDOW_S:
        q.popleft()
    if len(q) >= MAX_FAILURES:
        raise HTTPException(429, "Too many failed logins. Try again in a few minutes.")
    return q


@router.post("/token", response_model=Token)
def login(request: Request, form: OAuth2PasswordRequestForm = Depends()) -> Token:
    email = form.username.strip().lower()
    failures = _throttle(email)
    with request.app.state.sessions() as db:
        user = db.scalar(select(User).where(User.email == email))
        if not authenticate(user, form.password):
            failures.append(time.monotonic())
            raise HTTPException(401, "Wrong email or password", {"WWW-Authenticate": "Bearer"})
        failures.clear()
        record_event(db, user.user_id, "LOGIN", user.user_id)
        db.commit()
    token, ttl = create_token(user)
    return Token(access_token=token, expires_in=ttl, role=user.role)


@router.get("/me")
def me(user: User = Depends(current_user)) -> dict:
    return {"user_id": user.user_id, "email": user.email, "role": user.role}

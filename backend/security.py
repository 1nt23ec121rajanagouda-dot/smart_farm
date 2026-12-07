import hmac
import os
import secrets

from fastapi import Header, HTTPException

from backend.store import DATA


def key(kind):
    k = os.getenv("FARM_" + kind + "_KEY")
    if k:
        return k
    path = DATA / ("." + kind.lower() + "_key")
    if not path.exists():
        try:
            with os.fdopen(
                os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "w"
            ) as f:
                f.write(secrets.token_urlsafe(32))
        except FileExistsError:
            pass
    return path.read_text().strip()


def check(k, role):
    if not k or not hmac.compare_digest(k, key(role)):
        raise HTTPException(401, "Valid credential required")


def admin(x_api_key: str = Header(default="")):
    check(x_api_key, "ADMIN")


def device(x_api_key: str = Header(default="")):
    check(x_api_key, "ROVER")

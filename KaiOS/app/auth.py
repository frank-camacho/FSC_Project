from jose import jwt, JWTError
from fastapi import HTTPException, status
from .config import settings

def verify_token(token: str) -> dict:
    try:
        payload = jwt.decode(token, settings.jwt_secret, algorithms=[settings.jwt_algorithm])
        return payload
    except JWTError:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid token")

def require_claim(payload: dict, key: str):
    if key not in payload:
        raise HTTPException(status_code=401, detail=f"Missing claim '{key}'")
    return payload[key]

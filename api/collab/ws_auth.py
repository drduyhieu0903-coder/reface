"""Cookie-only WebSocket authentication with mandatory trusted Origin."""
from fastapi import WebSocket
from sqlalchemy import select

from api.auth import Principal, origin_allowed, token_hash
from api.config import Settings
from api.models import AuthSession, User, utcnow


def websocket_origin_allowed(websocket: WebSocket, settings: Settings) -> bool:
    own_origin = f"{'https' if websocket.url.scheme == 'wss' else 'http'}://{websocket.url.netloc}"
    origin = websocket.headers.get("origin")
    return bool(origin and origin_allowed(origin, own_origin, settings))


def authenticate_websocket(websocket: WebSocket, settings: Settings) -> Principal | None:
    if not websocket_origin_allowed(websocket, settings):
        return None
    raw = websocket.cookies.get(settings.session_cookie_name, "")
    if not raw or len(raw) > 512:
        return None
    with websocket.app.state.database.session() as session:
        result = session.execute(select(AuthSession, User).join(User, User.id == AuthSession.user_id)
            .where(AuthSession.token_hash == token_hash(raw), AuthSession.revoked_at.is_(None),
                   AuthSession.expires_at > utcnow(), User.is_active.is_(True))).one_or_none()
        if result is None:
            return None
        auth, user = result
        return Principal(user.id, user.email, user.role, auth.id, auth.expires_at, user.is_active, user.created_at, name=user.name)

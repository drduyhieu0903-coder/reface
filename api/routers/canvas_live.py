"""Live canvas transport, deliberately separate from HTTP auth dependencies."""
import asyncio
import json
import re
import uuid

from anyio import BrokenResourceError, CancelScope, ClosedResourceError
from fastapi import APIRouter, Depends, WebSocket, WebSocketDisconnect
from starlette.concurrency import run_in_threadpool

from api.config import Settings, get_settings
from api.collab.hub import PEER_DISCONNECTED, Peer, RoomFull
from api.collab.ws_auth import (authenticate_websocket, authenticate_websocket_ticket,
                                websocket_origin_allowed)
from api.sharing.access import resolve_canvas_access
from api.sharing.service import resolve_public_canvas

router = APIRouter(tags=["canvases"])
MAX_MESSAGE_BYTES = 262144


@router.websocket("/public/canvas/live")
async def public_canvas_live(websocket: WebSocket, settings: Settings = Depends(get_settings)):
    await websocket.accept()
    if not websocket_origin_allowed(websocket, settings):
        await websocket.close(4401)
        return

    hub = websocket.app.state.canvas_hub
    job_id = None
    guest = None
    try:
        # Send the token in the first message so URLs and access logs never contain it.
        # Accept either raw 43-char token (legacy) or JSON {"token": "...", "name": "..."}.
        first = await asyncio.wait_for(websocket.receive_text(), timeout=5)
        guest_name = "Bác sĩ khách"
        if first.startswith("{"):
            parsed = json.loads(first)
            token = parsed.get("token", "") if isinstance(parsed, dict) else ""
            raw_name = parsed.get("name", "") if isinstance(parsed, dict) else ""
            if isinstance(raw_name, str) and raw_name.strip():
                guest_name = raw_name.strip()[:40]
        else:
            token = first
        if not isinstance(token, str) or not re.fullmatch(r"[A-Za-z0-9_-]{43}", token):
            await websocket.close(4404)
            return

        def lookup():
            with websocket.app.state.database.session() as session:
                return resolve_public_canvas(session, token)

        job_id = await run_in_threadpool(lookup)
        if job_id is None:
            await websocket.close(4404)
            return
        guest = await hub.join_guest(job_id, token, websocket, name=guest_name)
        while True:
            packet = await websocket.receive()
            if packet["type"] == "websocket.disconnect":
                break
            text = packet.get("text")
            if text is None or len(text.encode("utf-8")) > MAX_MESSAGE_BYTES:
                continue
            try:
                msg = json.loads(text)
            except (ValueError, TypeError):
                continue
            if isinstance(msg, dict):
                await hub.handle_guest(job_id, guest, msg)
    except PermissionError:
        await websocket.close(4404)
    except RoomFull:
        await websocket.close(4429)
    except (TimeoutError, KeyError, ValueError):
        await websocket.close(4400)
    except PEER_DISCONNECTED:
        pass
    finally:
        if guest is not None and job_id is not None:
            with CancelScope(shield=True):
                await hub.leave_guest(job_id, websocket, conn=guest.conn)


@router.websocket("/canvases/{job_id}/live")
async def canvas_live(websocket: WebSocket, job_id: str, settings: Settings = Depends(get_settings)):
    # Complete the handshake so browsers receive our protocol close codes.
    # No canvas data is sent until cookie (or single-use ticket), Origin and access checks pass.
    await websocket.accept()
    if not websocket_origin_allowed(websocket, settings):
        await websocket.close(4401)
        return
    principal = await run_in_threadpool(authenticate_websocket, websocket, settings)
    if principal is None:
        # Cross-origin split deployment fallback (e.g. Vercel -> separate WS origin):
        # accept a single-use 30s ticket in the first JSON frame (never in URL/logs).
        try:
            raw_auth = await asyncio.wait_for(websocket.receive_text(), timeout=5)
            auth_msg = json.loads(raw_auth)
            ticket = auth_msg.get("ticket", "") if isinstance(auth_msg, dict) and auth_msg.get("t") == "auth" else ""
        except Exception:
            try:
                await websocket.close(4401)
            except PEER_DISCONNECTED:
                pass
            return
        if not isinstance(ticket, str) or not ticket:
            await websocket.close(4401)
            return
        principal = await run_in_threadpool(authenticate_websocket_ticket, websocket, settings, ticket, job_id)
    if principal is None:
        await websocket.close(4401)
        return
    hub = websocket.app.state.canvas_hub
    peer = None
    try:
        # join rechecks current access under the room lock.
        def access():
            with websocket.app.state.database.session() as session:
                return resolve_canvas_access(session, job_id, principal)
        resolved = await run_in_threadpool(access)
        if resolved is None:
            await websocket.close(4404)
            return
        peer = Peer(uuid.uuid4().hex, principal.id, principal.email,
                    principal.name or principal.email.split("@")[0], resolved.role, "", websocket)
        await hub.join(job_id, peer)
        while True:
            packet = await websocket.receive()
            if packet["type"] == "websocket.disconnect":
                break
            raw = packet.get("text")
            if raw is None or len(raw.encode("utf-8")) > MAX_MESSAGE_BYTES:
                await websocket.close(4400)
                break
            try:
                message = json.loads(raw)
            except (ValueError, RecursionError):
                await websocket.close(4400)
                break
            if not isinstance(message, dict):
                await websocket.close(4400)
                break
            await hub.handle(job_id, peer, message)
            if websocket.application_state.name == "DISCONNECTED":
                break
    except PermissionError:
        await websocket.close(4404)
    except RoomFull:
        await websocket.close(4429)
    except (WebSocketDisconnect, BrokenResourceError, ClosedResourceError):
        pass
    finally:
        if peer is not None:
            with CancelScope(shield=True):
                await hub.leave(job_id, peer.conn)

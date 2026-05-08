import json
import uuid
import redis
import redis.asyncio as aioredis
from core.config import REDIS_HOST, REDIS_PORT

_client = None
_client_async = None
MAX_HISTORY_MESSAGES = 50


def _r():
    global _client
    if _client is None:
        _client = redis.Redis(host=REDIS_HOST, port=REDIS_PORT, decode_responses=True)
    return _client


def _ra():
    global _client_async
    if _client_async is None:
        _client_async = aioredis.Redis(host=REDIS_HOST, port=REDIS_PORT, decode_responses=True)
    return _client_async


def _chat_key(user_id):
    return f"chat:{user_id}"


def _session_key(user_id):
    return f"session:{user_id}"


def _serialize(message) -> dict:
    return message if isinstance(message, dict) else dict(message)


def _sanitize(messages: list) -> list:
    clean = []
    for msg in messages:
        role = msg.get("role")
        if role == "tool":
            continue
        if role == "assistant" and "tool_calls" in msg:
            continue
        clean.append(msg)
    return clean


def _trim_history(user_id: str) -> None:
    key = _chat_key(user_id)
    length = _r().llen(key)
    if length > MAX_HISTORY_MESSAGES:
        excess = length - MAX_HISTORY_MESSAGES
        _r().ltrim(key, excess, -1)
        logger = __import__("logging").getLogger(__name__)
        logger.info(f"Redis xotira limiti: {excess} ta eski xabar tozalandi (user={user_id})")


async def _trim_history_async(user_id: str) -> None:
    key = _chat_key(user_id)
    length = await _ra().llen(key)
    if length > MAX_HISTORY_MESSAGES:
        excess = length - MAX_HISTORY_MESSAGES
        await _ra().ltrim(key, excess, -1)


def load_history(user_id: str) -> list:
    raw = _r().lrange(_chat_key(user_id), 0, -1)
    return _sanitize([json.loads(m) for m in raw])


async def load_history_async(user_id: str) -> list:
    raw = await _ra().lrange(_chat_key(user_id), 0, -1)
    return _sanitize([json.loads(m) for m in raw])


def save_message(user_id: str, message) -> None:
    serialized = _serialize(message)
    _r().rpush(_chat_key(user_id), json.dumps(serialized, ensure_ascii=False))
    _trim_history(user_id)


async def save_message_async(user_id: str, message) -> None:
    serialized = _serialize(message)
    await _ra().rpush(_chat_key(user_id), json.dumps(serialized, ensure_ascii=False))
    await _trim_history_async(user_id)


def clear_history(user_id: str) -> None:
    _r().delete(_chat_key(user_id))
    _r().delete(_session_key(user_id))


def history_len(user_id: str) -> int:
    return _r().llen(_chat_key(user_id))


async def history_len_async(user_id: str) -> int:
    return await _ra().llen(_chat_key(user_id))


_SESSION_TTL = 7 * 24 * 3600  # 7 kun


def get_or_create_session(user_id: str) -> str:
    session_id = _r().get(_session_key(user_id))
    if session_id:
        return session_id
    session_id = str(uuid.uuid4())
    _r().setex(_session_key(user_id), _SESSION_TTL, session_id)
    return session_id


async def get_or_create_session_async(user_id: str) -> str:
    session_id = await _ra().get(_session_key(user_id))
    if session_id:
        return session_id
    session_id = str(uuid.uuid4())
    await _ra().setex(_session_key(user_id), _SESSION_TTL, session_id)
    return session_id


def get_session(user_id: str) -> str | None:
    return _r().get(_session_key(user_id))

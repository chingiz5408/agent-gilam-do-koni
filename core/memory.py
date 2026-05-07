import json
import redis
from core.config import REDIS_HOST, REDIS_PORT

_client = None


def _r():
    global _client
    if _client is None:
        _client = redis.Redis(host=REDIS_HOST, port=REDIS_PORT, decode_responses=True)
    return _client


def _key(user_id):
    return f"chat:{user_id}"


def _serialize(message) -> dict:
    return message if isinstance(message, dict) else dict(message)


def _sanitize(messages: list) -> list:
    """Remove OpenAI-format tool messages that Anthropic rejects."""
    clean = []
    for msg in messages:
        role = msg.get("role")
        if role == "tool":
            continue
        if role == "assistant" and "tool_calls" in msg:
            continue
        clean.append(msg)
    return clean


def load_history(user_id: str) -> list:
    raw = _r().lrange(_key(user_id), 0, -1)
    return _sanitize([json.loads(m) for m in raw])


def save_message(user_id: str, message) -> None:
    serialized = _serialize(message)
    _r().rpush(_key(user_id), json.dumps(serialized, ensure_ascii=False))


def clear_history(user_id: str) -> None:
    _r().delete(_key(user_id))


def history_len(user_id: str) -> int:
    return _r().llen(_key(user_id))

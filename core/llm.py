import json
import anthropic
from core.config import ANTHROPIC_API_KEY, MODEL
import time

client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
client_async = anthropic.AsyncAnthropic(api_key=ANTHROPIC_API_KEY)

MAX_RETRIES = 3
RETRY_DELAY = 1


def _retry_api_call(func, *args, **kwargs):
    """API chaqiruvlar uchun retry logikasi (sync)."""
    last_error = None
    for attempt in range(MAX_RETRIES):
        try:
            return func(*args, **kwargs)
        except anthropic.RateLimitError as e:
            last_error = e
            if attempt < MAX_RETRIES - 1:
                time.sleep(RETRY_DELAY * (2 ** attempt))
                continue
            raise Exception(f"Rate limit: {str(e)}")
        except anthropic.APIConnectionError as e:
            last_error = e
            if attempt < MAX_RETRIES - 1:
                time.sleep(RETRY_DELAY)
                continue
            raise Exception(f"Ulanish xatosi: {str(e)}")
        except Exception as e:
            last_error = e
            if attempt < MAX_RETRIES - 1:
                time.sleep(RETRY_DELAY)
                continue
            raise
    raise last_error


def get_tools_schema():
    from tools.registry import TOOLS
    tools = []
    for name, info in TOOLS.items():
        tools.append({
            "name": name,
            "description": info["description"],
            "input_schema": {
                "type": "object",
                "properties": info["params"],
                "required": info.get("required", [])
            }
        })
    return tools


def _split_system(messages):
    system = next((m["content"] for m in messages if m["role"] == "system"), "")
    msgs = [m for m in messages if m["role"] != "system"]
    return system, msgs


# ── Sync versions (for agent.py CLI) ─────────────────────────

def chat_with_tools_stream(messages, tools=None):
    """Toollar bilan streaming chat (sync)."""
    if tools is None:
        tools = get_tools_schema()

    system, msgs = _split_system(messages)
    content_buf = []
    first = True

    try:
        stream = _retry_api_call(
            client.messages.stream,
            model=MODEL,
            max_tokens=4096,
            system=system,
            messages=msgs,
            tools=tools,
        )

        with stream as s:
            for text in s.text_stream:
                yield "token", text, first
                first = False
                content_buf.append(text)
            message = s.get_final_message()

        tool_uses = [b for b in message.content if b.type == "tool_use"]
        if tool_uses:
            tool_calls = []
            for tu in tool_uses:
                tool_calls.append({
                    "id": tu.id,
                    "type": "tool_use",
                    "name": tu.name,
                    "input": tu.input
                })
            yield "tool_calls", tool_calls, "".join(content_buf)

    except Exception as e:
        yield "error", str(e), False


def chat_stream(messages):
    """2-LLM uchun oddiy streaming (sync)."""
    system, msgs = _split_system(messages)
    first = True
    try:
        stream = _retry_api_call(
            client.messages.stream,
            model=MODEL,
            max_tokens=4096,
            system=system,
            messages=msgs,
        )
        with stream as s:
            for text in s.text_stream:
                yield text, first
                first = False
    except Exception as e:
        yield f"[Xatolik: {str(e)}]", False


# ── Async versions (for API) ─────────────────────────────────

async def chat_with_tools_stream_async(messages, tools=None):
    """Toollar bilan streaming chat (async).

    DIQQAT: client_async.messages.stream() async emas (oddiy def),
    u AsyncMessageStreamManager qaytaradi. async with __aenter__ da
    HTTP chaqiruv boshlanadi.
    """
    if tools is None:
        tools = get_tools_schema()

    system, msgs = _split_system(messages)
    content_buf = []
    first = True

    try:
        stream_manager = client_async.messages.stream(
            model=MODEL,
            max_tokens=4096,
            system=system,
            messages=msgs,
            tools=tools,
        )

        async with stream_manager as s:
            async for text in s.text_stream:
                yield "token", text, first
                first = False
                content_buf.append(text)
            message = await s.get_final_message()

        tool_uses = [b for b in message.content if b.type == "tool_use"]
        if tool_uses:
            tool_calls = []
            for tu in tool_uses:
                tool_calls.append({
                    "id": tu.id,
                    "type": "tool_use",
                    "name": tu.name,
                    "input": tu.input
                })
            yield "tool_calls", tool_calls, "".join(content_buf)

    except Exception as e:
        yield "error", str(e), False


async def chat_stream_async(messages):
    """2-LLM uchun oddiy streaming (async)."""
    system, msgs = _split_system(messages)
    first = True
    try:
        stream_manager = client_async.messages.stream(
            model=MODEL,
            max_tokens=4096,
            system=system,
            messages=msgs,
        )
        async with stream_manager as s:
            async for text in s.text_stream:
                yield text, first
                first = False
    except Exception as e:
        yield f"[Xatolik: {str(e)}]", False

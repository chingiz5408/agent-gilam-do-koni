import json
import time
import streamlit as st

from agent import system_message
from core.llm import chat_with_tools_stream, chat_stream
from tools.registry import execute_tool
from core.memory import load_history, save_message, clear_history, history_len

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Gilam Do'koni",
    page_icon="🏭",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* Asosiy fon */
    .stApp { background-color: #f8f4ef; }

    /* Sidebar */
    [data-testid="stSidebar"] { background-color: #2c1a0e; }
    [data-testid="stSidebar"] * { color: #f0e6d3 !important; }
    [data-testid="stSidebar"] .stTextInput input {
        background-color: #3d2510;
        color: #f0e6d3 !important;
        border: 1px solid #7a4f2e;
        border-radius: 8px;
    }
    [data-testid="stSidebar"] .stButton button {
        background-color: #7a4f2e;
        color: #f0e6d3 !important;
        border: none;
        border-radius: 8px;
    }
    [data-testid="stSidebar"] .stButton button:hover {
        background-color: #9b6642;
    }

    /* Chat maydon */
    [data-testid="stChatMessageContent"] {
        background-color: #ffffff;
        border-radius: 12px;
        padding: 4px;
    }
    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"])
        [data-testid="stChatMessageContent"] {
        background-color: #ede3d6;
    }

    /* Tool expander */
    .stExpander {
        border: 1px solid #d4b896 !important;
        border-radius: 10px !important;
        background: #fdf8f3 !important;
    }
    .stExpander summary { color: #7a4f2e !important; font-weight: 600; }

    /* Timing */
    .timing-badge {
        display: inline-block;
        background: #ede3d6;
        border-radius: 6px;
        padding: 2px 8px;
        font-size: 0.78rem;
        color: #7a4f2e;
        margin-right: 6px;
    }

    /* Header */
    .main-header {
        background: linear-gradient(135deg, #2c1a0e 0%, #7a4f2e 100%);
        padding: 20px 28px;
        border-radius: 14px;
        margin-bottom: 20px;
    }
    .main-header h1 { color: #f0e6d3 !important; margin: 0; font-size: 1.8rem; }
    .main-header p  { color: #c9a882 !important; margin: 4px 0 0; }

    /* Metric */
    [data-testid="stMetricValue"] { color: #f0e6d3 !important; }
    [data-testid="stMetricLabel"] { color: #c9a882 !important; }
    [data-testid="metric-container"] { background: #3d2510; border-radius: 10px; padding: 8px; }
</style>
""", unsafe_allow_html=True)


# ── Yordamchi funksiyalar ─────────────────────────────────────────────────────
def _redis_ok() -> bool:
    try:
        history_len("__ping__")
        return True
    except Exception:
        return False


def _load_display_messages(uid: str) -> list[dict]:
    """Redis dan faqat matn content li user/assistant xabarlarni yuklaydi (display uchun)."""
    try:
        return [
            m for m in load_history(uid)
            if m.get("role") in ("user", "assistant")
            and isinstance(m.get("content"), str)
            and m.get("content")
        ]
    except Exception:
        return []


def _format_args(args_str: str) -> str:
    try:
        return json.dumps(json.loads(args_str), ensure_ascii=False, indent=2)
    except Exception:
        return args_str


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## � Gilam Do'koni")
    st.markdown("*AI Yordamchi*")
    st.divider()

    user_id = st.text_input("👤 Mijoz ID", value="guest", placeholder="guest123")
    redis_available = _redis_ok()

    col1, col2 = st.columns(2)
    with col1:
        try:
            count = history_len(user_id)
        except Exception:
            count = 0
        st.metric("Xabarlar", count)
    with col2:
        st.metric("Redis", "✅" if redis_available else "❌")

    st.divider()

    if st.button("🗑️  Suhbatni tozala", use_container_width=True):
        if redis_available:
            clear_history(user_id)
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.caption("**Mavjud toollar:**")
    tools_list = [
        ("🔍", "semantic_product_search"),
        ("📦", "product_catalog"),
        ("📊", "stock_check"),
        ("💰", "price_calculator"),
        ("🏭", "company"),
        ("🔢", "calculator"),
        ("📝", "submit_complaint"),
        ("❓", "faq_search"),
    ]
    for icon, name in tools_list:
        st.caption(f"{icon} `{name}`")


# ── Session state ─────────────────────────────────────────────────────────────
if "prev_user_id" not in st.session_state:
    st.session_state.prev_user_id = None

if st.session_state.prev_user_id != user_id or "messages" not in st.session_state:
    st.session_state.messages = _load_display_messages(user_id)
    st.session_state.prev_user_id = user_id

if not redis_available:
    st.warning("⚠️ Redis ulanmagan — suhbat tarixi saqlanmaydi.")


# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="main-header">
  <h1>� Gilam Do'koni</h1>
  <p>Mahsulotlar, narxlar va ombor bo'yicha AI yordamchi</p>
</div>
""", unsafe_allow_html=True)


# ── Chat tarixi ───────────────────────────────────────────────────────────────
for msg in st.session_state.messages:
    with st.chat_message(msg["role"], avatar="🧑" if msg["role"] == "user" else "🤖"):
        st.markdown(msg["content"])


# ── Chat input ────────────────────────────────────────────────────────────────
if prompt := st.chat_input("Savolingizni yozing..."):

    with st.chat_message("user", avatar="🧑"):
        st.markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})

    user_message = {"role": "user", "content": prompt}
    if redis_available:
        history = [
            m for m in load_history(user_id)
            if m.get("role") in ("user", "assistant")
        ]
    else:
        history = [
            {"role": m["role"], "content": m["content"]}
            for m in st.session_state.messages[:-1]
            if m.get("role") in ("user", "assistant")
        ]
    request_messages = [system_message] + history + [user_message]

    t_start = time.perf_counter()
    timing: dict[str, float] = {}

    with st.chat_message("assistant", avatar="🤖"):
        buf: list[str] = []
        tool_calls = None
        placeholder = st.empty()

        # ── 1-LLM stream ──────────────────────────────────────────────────────
        for event, data, extra in chat_with_tools_stream(request_messages):
            if event == "token":
                if extra:                        # is_first
                    timing["TTFT-1"] = time.perf_counter() - t_start
                buf.append(data)
                placeholder.markdown("".join(buf) + "▌")
            elif event == "tool_calls":
                tool_calls = data

        timing["1-LLM"] = time.perf_counter() - t_start

        # ── Tool yo'li ────────────────────────────────────────────────────────
        if tool_calls:
            placeholder.empty()

            # Anthropic format: assistant content array
            assistant_content = []
            if buf:
                assistant_content.append({"type": "text", "text": "".join(buf)})
            for tc in tool_calls:
                assistant_content.append({
                    "type": "tool_use",
                    "id": tc["id"],
                    "name": tc["name"],
                    "input": tc["input"]
                })
            first_assistant_dict: dict = {"role": "assistant", "content": assistant_content}

            tool_result_contents: list[dict] = []

            for tc in tool_calls:
                tool_name = tc["name"]
                tool_args_str = json.dumps(tc["input"])

                with st.status(f"🔧 {tool_name}", expanded=False) as status:
                    st.code(_format_args(tool_args_str), language="json")
                    t_tool = time.perf_counter()
                    result = execute_tool(tool_name, tool_args_str)
                    timing["tool"] = time.perf_counter() - t_tool
                    st.markdown(f"```\n{result}\n```")
                    status.update(label=f"✅ {tool_name}", state="complete")

                tool_result_contents.append({
                    "type": "tool_result",
                    "tool_use_id": tc["id"],
                    "content": str(result),
                })

            tool_result_message = {"role": "user", "content": tool_result_contents}
            request_messages.append(first_assistant_dict)
            request_messages.append(tool_result_message)

            # ── 2-LLM stream ──────────────────────────────────────────────────
            final_buf: list[str] = []
            final_ph = st.empty()

            for token, is_first in chat_stream(request_messages):
                if is_first:
                    timing["TTFT-2"] = time.perf_counter() - t_start
                final_buf.append(token)
                final_ph.markdown("".join(final_buf) + "▌")

            final_ph.markdown("".join(final_buf))
            timing["2-LLM"] = time.perf_counter() - (t_start + timing["1-LLM"])

            final_content = "".join(final_buf)
            final_assistant = {"role": "assistant", "content": final_content}

            if redis_available:
                save_message(user_id, user_message)
                save_message(user_id, first_assistant_dict)
                save_message(user_id, tool_result_message)
                save_message(user_id, final_assistant)

            st.session_state.messages.append({"role": "assistant", "content": final_content})

        # ── Tool yo'q ─────────────────────────────────────────────────────────
        else:
            content = "".join(buf)
            placeholder.markdown(content)
            timing["Stream"] = time.perf_counter() - t_start

            if redis_available:
                save_message(user_id, user_message)
                save_message(user_id, {"role": "assistant", "content": content})

            st.session_state.messages.append({"role": "assistant", "content": content})

        # ── Timing ko'rsatkichlari ─────────────────────────────────────────────
        timing["JAMI"] = time.perf_counter() - t_start
        badges = "".join(
            f'<span class="timing-badge">⏱ {k}: {v*1000:.0f}ms</span>'
            for k, v in timing.items()
        )
        st.markdown(f'<div style="margin-top:8px">{badges}</div>', unsafe_allow_html=True)

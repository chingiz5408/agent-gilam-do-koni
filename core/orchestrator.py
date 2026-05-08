import asyncio
import logging
from dataclasses import dataclass, field
from typing import Optional

from core.intent import classify, is_skip_intent, is_short_utterance, has_business_keywords, has_recall_keywords, count_business_keywords, has_question
from core.memory import load_history, load_history_async, save_message, save_message_async, get_or_create_session, get_or_create_session_async
from core.timing import QueryTimer
from db.vector_db import search_user_memory, search_business_faq, index_user_utterance
from db.history_db import save_conversation_pair

logger = logging.getLogger(__name__)


# ── Data classes ─────────────────────────────────────────────

@dataclass
class RetrievalPlan:
    skip_retrieval: bool = False
    read_redis: bool = True
    read_qdrant_user: bool = False
    read_qdrant_faq: bool = False
    read_pg_profile: bool = False
    user_memory_limit: int = 3
    reason: str = ""


@dataclass
class MemoryContext:
    working_context: list = field(default_factory=list)
    user_memory: list = field(default_factory=list)
    faq_results: list = field(default_factory=list)
    user_profile: dict = field(default_factory=dict)


@dataclass
class OrchestratorResult:
    prompt_messages: list
    retrieval_plan: RetrievalPlan
    memory_context: MemoryContext
    session_id: str
    user_id: str
    intent: str


# ── Intent-based decision engine ─────────────────────────────

def _plan_retrieval(user_id: str, text: str, msg_count: int) -> RetrievalPlan:
    intent = classify(text)

    if is_skip_intent(intent):
        return RetrievalPlan(skip_retrieval=True, reason=f"intent={intent}")

    plan = RetrievalPlan()

    # New session → load user profile + semantic memory
    if msg_count <= 2:
        plan.read_pg_profile = True
        plan.read_qdrant_user = True
        plan.reason = "new session"

    # Business FAQ: only when user asks a question with business keywords
    # or has 2+ business keywords (shows clear intent)
    if intent in ("product_query", "order"):
        plan.read_qdrant_faq = True
        plan.reason += " + business_faq"

    # Memory recall → deep semantic search
    if intent == "memory_recall" or has_recall_keywords(text):
        plan.read_qdrant_user = True
        plan.user_memory_limit = 5
        plan.reason += " + deep recall"

    # Complaint → always load user memory for context
    if intent == "complaint":
        plan.read_qdrant_user = True
        plan.user_memory_limit = 5
        plan.reason += " + complaint context"

    return plan


# ── Retrieval execution (parallel) ───────────────────────────

async def _execute_plan(user_id: str, text: str, plan: RetrievalPlan) -> MemoryContext:
    ctx = MemoryContext()
    timer = QueryTimer("orchestrator_exec")

    if plan.skip_retrieval:
        ctx.working_context = await load_history_async(user_id)
        return ctx

    timer.start()

    async def load_redis():
        ctx.working_context = await load_history_async(user_id)

    async def load_user_memory():
        timer.mark("qdrant_user_start")
        ctx.user_memory = await asyncio.to_thread(search_user_memory, text, user_id=user_id, limit=plan.user_memory_limit)
        timer.mark("qdrant_user_end")

    async def load_faq():
        timer.mark("qdrant_faq_start")
        ctx.faq_results = await asyncio.to_thread(search_business_faq, text, limit=3)
        timer.mark("qdrant_faq_end")

    timer.mark("redis_start")
    tasks = [load_redis()]
    if plan.read_qdrant_user:
        tasks.append(load_user_memory())
    if plan.read_qdrant_faq:
        tasks.append(load_faq())

    await asyncio.gather(*tasks)
    timer.mark("exec_done")
    timer.log()
    return ctx


# ── Context builder ──────────────────────────────────────────

def _build_prompt(system_msg: dict, ctx: MemoryContext, user_text: str, plan: RetrievalPlan) -> list:
    messages = [system_msg]

    if plan.skip_retrieval:
        messages += ctx.working_context
        messages.append({"role": "user", "content": user_text})
        return messages

    # Inject semantic memory as context
    memory_blocks = []

    if ctx.user_memory:
        lines = [f"Avval siz: {m['text']}" for m in ctx.user_memory]
        memory_blocks.append("Xotira (oldingi suhbatlardan):\n" + "\n".join(lines))

    if ctx.faq_results:
        lines = [f"Q: {m['question']}\nJ: {m['answer']}" for m in ctx.faq_results]
        memory_blocks.append("Bilim bazasi:\n" + "\n".join(lines))

    if memory_blocks:
        messages.append({"role": "user", "content": "\n\n---\n\n".join(memory_blocks)})

    messages += ctx.working_context
    messages.append({"role": "user", "content": user_text})
    return messages


# ── Post-response update decision ────────────────────────────

async def _update(user_id: str, session_id: str, user_text: str,
                  assistant_text: str, intent: str, msg_count: int):
    timer = QueryTimer("orchestrator_update")
    timer.start()
    tasks = []

    timer.mark("pg_save_start")
    tasks.append(save_conversation_pair(session_id, user_id, user_text, assistant_text))

    if not is_short_utterance(user_text) and not is_skip_intent(intent):
        timer.mark("qdrant_index_start")
        tasks.append(asyncio.to_thread(
            index_user_utterance, user_id, session_id, user_text, intent, msg_count
        ))

    timer.mark("redis_save_start")
    await asyncio.gather(
        save_message_async(user_id, {"role": "user", "content": user_text}),
        save_message_async(user_id, {"role": "assistant", "content": assistant_text}),
        *tasks,
        return_exceptions=True,
    )
    timer.mark("update_done")
    timer.log()


# ── Public API ───────────────────────────────────────────────

class MemoryOrchestrator:

    async def process(self, system_msg: dict, user_id: str, user_text: str) -> OrchestratorResult:
        timer = QueryTimer("orchestrator_process")
        timer.start()

        timer.mark("session_load")
        session_id = await get_or_create_session_async(user_id)
        history = await load_history_async(user_id)
        msg_count = len(history)

        timer.mark("intent_classify")
        intent = classify(user_text)

        timer.mark("plan_retrieval")
        plan = _plan_retrieval(user_id, user_text, msg_count)
        ctx = await _execute_plan(user_id, user_text, plan)
        prompt = _build_prompt(system_msg, ctx, user_text, plan)

        timer.mark("process_done")
        timer.log(f"intent={intent} plan={plan.reason} skip={plan.skip_retrieval}")

        return OrchestratorResult(
            prompt_messages=prompt,
            retrieval_plan=plan,
            memory_context=ctx,
            session_id=session_id,
            user_id=user_id,
            intent=intent,
        )

    async def update(self, result: OrchestratorResult, assistant_text: str):
        await _update(
            user_id=result.user_id,
            session_id=result.session_id,
            user_text=result.prompt_messages[-1]["content"],
            assistant_text=assistant_text,
            intent=result.intent,
            msg_count=len(result.memory_context.working_context),
        )

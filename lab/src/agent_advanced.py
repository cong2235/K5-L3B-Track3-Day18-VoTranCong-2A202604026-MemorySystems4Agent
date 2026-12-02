from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Callable

from config import LabConfig, load_config
from memory_store import (
    CompactMemoryManager,
    UserProfileStore,
    answer_from_facts,
    estimate_tokens,
    extract_confident_updates,
)
from model_provider import build_chat_model

# ---------------------------------------------------------------------------
# Bonus B3: live mode through Amazon Bedrock (Converse API).
# `model_provider.py` is frozen and has no Bedrock provider, so the live client lives here.
# Credentials come only from the standard AWS environment variables; nothing is stored in the repo.
# ---------------------------------------------------------------------------
LIVE_PROVIDER_ENV = "LIVE_PROVIDER"  # set to "bedrock" to enable live mode
BEDROCK_MODEL_ENV = "BEDROCK_MODEL_ID"
DEFAULT_BEDROCK_MODEL = "global.anthropic.claude-haiku-4-5-20251001-v1:0"

ChatFn = Callable[[str, list[dict[str, str]]], str]


def live_bedrock_enabled(force_offline: bool) -> bool:
    forced_offline = os.getenv("LAB_FORCE_OFFLINE", "").strip().lower() in {"1", "true", "yes", "on"}
    return (
        not force_offline
        and not forced_offline
        and os.getenv(LIVE_PROVIDER_ENV, "").strip().lower() == "bedrock"
        and bool(os.getenv("AWS_ACCESS_KEY_ID"))
    )


def _alternate(messages: list[dict[str, str]]) -> list[dict[str, str]]:
    """Converse needs user-first, strictly alternating turns: drop leading assistant, merge repeats."""

    turns: list[dict[str, str]] = []
    for message in messages:
        if not turns and message["role"] != "user":
            continue
        if turns and turns[-1]["role"] == message["role"]:
            turns[-1] = {"role": message["role"], "content": turns[-1]["content"] + "\n" + message["content"]}
        else:
            turns.append(dict(message))
    return turns


class BedrockChat:
    """Minimal Bedrock chat client that also records real API usage for the cost report."""

    def __init__(self, model_id: str | None = None, max_tokens: int = 300) -> None:
        import boto3  # lazy: offline mode never needs boto3

        self.model_id = model_id or os.getenv(BEDROCK_MODEL_ENV) or DEFAULT_BEDROCK_MODEL
        self.max_tokens = max_tokens
        self.client = boto3.client("bedrock-runtime", region_name=os.getenv("AWS_DEFAULT_REGION") or "ap-southeast-2")
        self.calls = 0
        self.input_tokens = 0
        self.output_tokens = 0

    def __call__(self, system: str, messages: list[dict[str, str]]) -> str:
        response = self.client.converse(
            modelId=self.model_id,
            system=[{"text": system}],
            messages=[{"role": m["role"], "content": [{"text": m["content"]}]} for m in _alternate(messages)],
            inferenceConfig={"maxTokens": self.max_tokens, "temperature": 0},
        )
        self.calls += 1
        self.input_tokens += int(response["usage"]["inputTokens"])
        self.output_tokens += int(response["usage"]["outputTokens"])
        return "".join(part.get("text", "") for part in response["output"]["message"]["content"]).strip()


def advanced_system_prompt(profile: str, summary: str) -> str:
    return (
        "Bạn là trợ lý cá nhân nói tiếng Việt. Trả lời ngắn gọn, tối đa 3 câu.\n"
        "Hồ sơ bền vững của người dùng (User.md, luôn là thông tin mới nhất, ưu tiên hơn lịch sử):\n"
        f"{profile.strip() or '(trống)'}\n"
        f"Tóm tắt phần hội thoại cũ đã được nén:\n{summary.strip() or '(chưa có)'}\n"
        "Khi người dùng hỏi về bản thân họ, chỉ dùng giá trị hiện tại trong hồ sơ; không nhắc giá trị cũ đã bị "
        "đính chính. Nếu hồ sơ không có thông tin thì nói là chưa biết, không bịa."
    )


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


class AdvancedAgent:
    """Agent B with three memory layers:

    1. within-session memory (recent messages in `CompactMemoryManager`)
    2. persistent `User.md` per user (survives new threads and new instances)
    3. compact memory: older messages of a long thread folded into a bounded summary

    Memory handling is identical offline and live; only the response generator differs.
    """

    def __init__(
        self,
        config: LabConfig | None = None,
        force_offline: bool = False,
        decay_half_life: int | None = None,
        live_chat: ChatFn | None = None,
    ) -> None:
        """`decay_half_life` (bonus B2): turns after which an unrepeated soft fact fades; None = off.
        `live_chat` (bonus B3): a chat function; by default Bedrock when LIVE_PROVIDER=bedrock."""

        self.config = config or load_config()
        self.force_offline = force_offline
        self.decay_half_life = decay_half_life
        self.profile_store = UserProfileStore(self.config.state_dir / "profiles")
        self.compact_memory = CompactMemoryManager(
            threshold_tokens=self.config.compact_threshold_tokens,
            keep_messages=self.config.compact_keep_messages,
        )
        self.thread_tokens: dict[str, int] = {}
        self.thread_prompt_tokens: dict[str, int] = {}
        self.live_failures = 0

        self.live_chat: ChatFn | None = None
        if not force_offline:
            self.live_chat = live_chat or (BedrockChat() if live_bedrock_enabled(force_offline) else None)
        self.langchain_agent = None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Return `{"response": str, "prompt_tokens": int, "mode": "offline" | "live" | "live-fallback"}`."""

        if self.live_chat is not None:
            return self._reply(user_id, thread_id, message, live=True)
        return self._reply_offline(user_id, thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        return self.thread_tokens.get(thread_id, 0)

    def prompt_token_usage(self, thread_id: str) -> int:
        return self.thread_prompt_tokens.get(thread_id, 0)

    def memory_file_size(self, user_id: str) -> int:
        return self.profile_store.file_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        return self.compact_memory.compaction_count(thread_id)

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        return self._reply(user_id, thread_id, message, live=False)

    def _reply(self, user_id: str, thread_id: str, message: str, live: bool) -> dict[str, Any]:
        # 1-2. extract stable facts from the message and persist them to User.md
        # (bonus B1: facts below config.confidence_threshold are not written)
        updates = extract_confident_updates(message, self.config.confidence_threshold)
        self.profile_store.update_facts(user_id, updates)
        if self.decay_half_life:  # bonus B2: advance the turn clock, then forget faded soft facts
            self.profile_store.tick(user_id, list(updates))
            self.profile_store.decay(user_id, self.decay_half_life)
        # 3. append the user message (may trigger compaction)
        self.compact_memory.append(thread_id, "user", message)
        # 4-5. prompt load and response
        mode = "offline"
        if live:
            context = self.compact_memory.context(thread_id)
            system = advanced_system_prompt(self.profile_store.read_text(user_id), str(context["summary"]))
            recent: list[dict[str, str]] = context["messages"]  # type: ignore[assignment]
            # live prompt = system (which carries profile + summary) + recent, current message once
            prompt_tokens = estimate_tokens(system) + sum(estimate_tokens(m["content"]) for m in recent)
            try:
                response = self.live_chat(system, recent)  # type: ignore[misc]
                mode = "live"
            except Exception:  # network/quota errors: keep the conversation going deterministically
                self.live_failures += 1
                response = self._offline_response(user_id, thread_id, message)
                mode = "live-fallback"
        else:
            prompt_tokens = self._estimate_prompt_context_tokens(user_id, thread_id)
            response = self._offline_response(user_id, thread_id, message)
        # 6. append assistant reply, update counters
        self.compact_memory.append(thread_id, "assistant", response)
        self.thread_tokens[thread_id] = self.token_usage(thread_id) + estimate_tokens(message) + estimate_tokens(response)
        self.thread_prompt_tokens[thread_id] = self.prompt_token_usage(thread_id) + prompt_tokens
        return {"response": response, "prompt_tokens": prompt_tokens, "mode": mode}

    def _estimate_prompt_context_tokens(self, user_id: str, thread_id: str) -> int:
        context = self.compact_memory.context(thread_id)
        recent = sum(estimate_tokens(m["content"]) for m in context["messages"])  # type: ignore[union-attr]
        return (
            estimate_tokens(self.profile_store.read_text(user_id))
            + estimate_tokens(str(context["summary"]))
            + recent
        )

    def _offline_response(self, user_id: str, thread_id: str, message: str) -> str:
        return answer_from_facts(message, self.profile_store.facts(user_id))

    def _maybe_build_langchain_agent(self):
        """Not used: live mode goes through `BedrockChat` (the frozen provider list has no Bedrock)."""

        raise NotImplementedError

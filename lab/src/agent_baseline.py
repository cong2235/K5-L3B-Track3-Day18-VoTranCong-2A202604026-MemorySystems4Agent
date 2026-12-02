from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from config import LabConfig, load_config
from memory_store import answer_from_facts, estimate_tokens, extract_profile_updates, merge_profile
from model_provider import build_chat_model


BASELINE_SYSTEM = (
    "Bạn là trợ lý nói tiếng Việt. Trả lời ngắn gọn, tối đa 3 câu. Chỉ dựa vào cuộc hội thoại hiện tại; "
    "nếu không biết thông tin về người dùng thì nói là chưa biết, không bịa."
)


@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0


class BaselineAgent:
    """Agent A: within-thread memory only.

    The whole thread history is re-sent every turn (no compaction) and nothing is persisted,
    so a new thread id starts with zero knowledge even for the same user.
    """

    def __init__(
        self,
        config: LabConfig | None = None,
        force_offline: bool = False,
        live_chat: Callable[[str, list[dict[str, str]]], str] | None = None,
    ) -> None:
        """`live_chat` (bonus B3): chat function; by default Bedrock when LIVE_PROVIDER=bedrock."""

        self.config = config or load_config()
        self.force_offline = force_offline
        self.sessions: dict[str, SessionState] = {}
        self.live_failures = 0
        self.live_chat = None
        if not force_offline:
            from agent_advanced import BedrockChat, live_bedrock_enabled  # lazy: avoids import cycle

            self.live_chat = live_chat or (BedrockChat() if live_bedrock_enabled(force_offline) else None)

        # (Tuỳ chọn, bonus) bật live mode khi config cho phép, ví dụ:
        # if not force_offline and self.config.live_mode:
        #     self.langchain_agent = self._maybe_build_langchain_agent()
        self.langchain_agent = None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Return `{"response": str, "prompt_tokens": int, "mode": ...}`."""

        if self.live_chat is not None:
            return self._reply_live(thread_id, message)
        return self._reply_offline(thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        session = self.sessions.get(thread_id)
        return session.token_usage if session else 0

    def prompt_token_usage(self, thread_id: str) -> int:
        session = self.sessions.get(thread_id)
        return session.prompt_tokens_processed if session else 0

    def compaction_count(self, thread_id: str) -> int:
        # Baseline has no compact memory.
        return 0

    def memory_file_size(self, user_id: str) -> int:
        # Baseline has no persistent memory file, so memory growth is always 0.
        return 0

    def _thread_facts(self, session: SessionState) -> dict[str, str]:
        """Facts the model could read off the visible thread history (this thread only)."""

        facts: dict[str, str] = {}
        for item in session.messages:
            if item["role"] == "user":
                facts = merge_profile(facts, extract_profile_updates(item["content"]))
        return facts

    def _reply_offline(self, thread_id: str, message: str) -> dict[str, Any]:
        session = self.sessions.setdefault(thread_id, SessionState())
        session.messages.append({"role": "user", "content": message})
        # Prompt = entire thread so far, current message included exactly once.
        prompt_tokens = sum(estimate_tokens(m["content"]) for m in session.messages)
        response = answer_from_facts(message, self._thread_facts(session))
        session.messages.append({"role": "assistant", "content": response})
        session.token_usage += estimate_tokens(message) + estimate_tokens(response)
        session.prompt_tokens_processed += prompt_tokens
        return {"response": response, "prompt_tokens": prompt_tokens, "mode": "offline"}

    def _reply_live(self, thread_id: str, message: str) -> dict[str, Any]:
        """Live control group: the model sees this thread's full history and nothing else."""

        session = self.sessions.setdefault(thread_id, SessionState())
        session.messages.append({"role": "user", "content": message})
        prompt_tokens = estimate_tokens(BASELINE_SYSTEM) + sum(estimate_tokens(m["content"]) for m in session.messages)
        try:
            response = self.live_chat(BASELINE_SYSTEM, session.messages)  # type: ignore[misc]
            mode = "live"
        except Exception:
            self.live_failures += 1
            response = answer_from_facts(message, self._thread_facts(session))
            mode = "live-fallback"
        session.messages.append({"role": "assistant", "content": response})
        session.token_usage += estimate_tokens(message) + estimate_tokens(response)
        session.prompt_tokens_processed += prompt_tokens
        return {"response": response, "prompt_tokens": prompt_tokens, "mode": mode}

    def _maybe_build_langchain_agent(self):
        """TUỲ CHỌN (bonus live mode) — bỏ qua được nếu chỉ làm offline.

        Optionally wire `create_agent` + `InMemorySaver` here.

        Use `build_chat_model(self.config.model)` so the baseline can run with any supported provider.
        """

        raise NotImplementedError

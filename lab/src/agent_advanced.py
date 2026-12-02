from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from config import LabConfig, load_config
from memory_store import (
    CompactMemoryManager,
    UserProfileStore,
    answer_from_facts,
    estimate_tokens,
    extract_confident_updates,
)
from model_provider import build_chat_model


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


class AdvancedAgent:
    """Agent B with three memory layers:

    1. within-session memory (recent messages in `CompactMemoryManager`)
    2. persistent `User.md` per user (survives new threads and new instances)
    3. compact memory: older messages of a long thread folded into a bounded summary
    """

    def __init__(
        self,
        config: LabConfig | None = None,
        force_offline: bool = False,
        decay_half_life: int | None = None,
    ) -> None:
        """`decay_half_life` (bonus B2): turns after which an unrepeated soft fact fades; None = off."""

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

        # (Tuỳ chọn, bonus) bật live mode khi config cho phép, ví dụ:
        # if not force_offline and self.config.live_mode:
        #     self.langchain_agent = self._maybe_build_langchain_agent()
        self.langchain_agent = None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Return `{"response": str, ...}`; only the offline deterministic path is implemented."""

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
        # 1-2. extract stable facts from the message and persist them to User.md
        # (bonus B1: facts below config.confidence_threshold are not written)
        updates = extract_confident_updates(message, self.config.confidence_threshold)
        self.profile_store.update_facts(user_id, updates)
        if self.decay_half_life:  # bonus B2: advance the turn clock, then forget faded soft facts
            self.profile_store.tick(user_id, list(updates))
            self.profile_store.decay(user_id, self.decay_half_life)
        # 3. append the user message (may trigger compaction)
        self.compact_memory.append(thread_id, "user", message)
        # 4. prompt load: profile + summary + recent (current message already inside recent)
        prompt_tokens = self._estimate_prompt_context_tokens(user_id, thread_id)
        # 5. response from persisted memory
        response = self._offline_response(user_id, thread_id, message)
        # 6. append assistant reply, update counters
        self.compact_memory.append(thread_id, "assistant", response)
        self.thread_tokens[thread_id] = self.token_usage(thread_id) + estimate_tokens(message) + estimate_tokens(response)
        self.thread_prompt_tokens[thread_id] = self.prompt_token_usage(thread_id) + prompt_tokens
        return {"response": response, "prompt_tokens": prompt_tokens, "mode": "offline"}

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
        """TUỲ CHỌN (bonus live mode) — bỏ qua được nếu chỉ làm offline.

        Wire a live agent with tools and compact middleware.

        High-level design:
        - `build_chat_model(self.config.model)` for the selected provider
        - `InMemorySaver` for short-term thread state
        - tool to read `User.md`
        - tool to write/edit `User.md`
        - dynamic prompt that injects profile memory
        - summarization middleware for long threads
        """

        raise NotImplementedError

"""Bonus B1 (confidence threshold) and B2 (memory decay) tests. Deterministic and offline."""

from __future__ import annotations

from pathlib import Path

from agent_advanced import AdvancedAgent
from config import load_config
from memory_store import (
    estimate_tokens,
    UserProfileStore,
    extract_confident_updates,
    extract_profile_updates,
    fact_confidence,
    fact_strength,
)


def make_config(tmp_path: Path, threshold: float = 0.7):
    config = load_config(tmp_path)
    config.state_dir = tmp_path / "state"
    config.confidence_threshold = threshold
    return config


# --- B1 ------------------------------------------------------------------------------------
def test_confidence_low_for_hedged_and_high_for_explicit() -> None:
    assert fact_confidence("location", "Mình đang sống ở Huế.") == 0.95
    assert fact_confidence("location", "Hình như mình đang sống ở Huế.") == 0.55
    assert fact_confidence("favorite_drink", "Chắc là mình thích uống trà sữa.") == 0.35
    assert fact_confidence("response_style", "Nếu có thể hãy trả lời ngắn gọn.") == 0.75  # style is not hedged


def test_threshold_filters_hedged_facts_but_keeps_confident_ones() -> None:
    hedged = "Hình như mình đang sống ở Huế."
    assert extract_profile_updates(hedged) == {"location": "Huế"}  # extracted ...
    assert extract_confident_updates(hedged, 0.7) == {}  # ... but not trusted
    assert extract_confident_updates(hedged, 0.0) == {"location": "Huế"}  # threshold really changes behaviour
    assert extract_confident_updates("Mình đang sống ở Huế.", 0.7) == {"location": "Huế"}
    # a strict threshold trades recall for precision: weakly-phrased true facts are dropped
    assert extract_confident_updates("Mình nuôi con mèo tên Mun.", 0.7) == {"pet": "mèo tên Mun"}
    assert extract_confident_updates("Mình nuôi con mèo tên Mun.", 0.95) == {}


def test_low_confidence_sentence_does_not_override_earlier_fact() -> None:
    message = "Mình đang sống ở Huế. Hình như mình sắp chuyển về Đà Lạt."
    assert extract_confident_updates(message, 0.7) == {"location": "Huế"}
    assert extract_confident_updates(message, 0.0) == {"location": "Đà Lạt"}


def test_agent_uses_config_confidence_threshold(tmp_path: Path) -> None:
    for threshold, expected in ((0.7, "Huế"), (0.0, "Đà Lạt")):
        config = make_config(tmp_path / str(threshold), threshold)
        agent = AdvancedAgent(config, force_offline=True)
        agent.reply("u", "learn", "Mình đang sống ở Huế.")
        agent.reply("u", "learn", "Hình như mình sắp chuyển về Đà Lạt.")
        assert expected in agent.reply("u", "fresh", "Mình đang ở đâu?")["response"]


# --- B2 ------------------------------------------------------------------------------------
def test_fact_strength_is_deterministic_and_grows_with_repetition() -> None:
    once = {"count": 1, "last": 1}
    many = {"count": 4, "last": 1}
    assert fact_strength(once, 1, 10) == 0.5
    assert fact_strength(once, 11, 10) == 0.25  # one half-life later
    assert fact_strength(many, 11, 10) == 0.5  # same age, repeated fact is stronger (capped at 1.0)
    assert fact_strength(many, 11, 10) > fact_strength(once, 11, 10)


def test_decay_forgets_rare_soft_fact_keeps_repeated_and_identity(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    agent = AdvancedAgent(config, force_offline=True, decay_half_life=10)
    agent.reply("u", "t1", "Mình tên là Lan. Mình thích Python. Mình nuôi con mèo tên Mun.")
    for turn in (5, 9, 13):
        agent.reply("u", f"t{turn}", "Mình thích Python.")
    for turn in range(14, 30):
        agent.reply("u", f"t{turn}", "Hôm nay trời đẹp.")
    facts = agent.profile_store.facts("u")
    assert facts["name"] == "Lan"  # identity never decays
    assert "Python" in facts["interests"]  # reinforced
    assert "pet" not in facts  # stated once, forgotten: also the documented risk of decay


def test_decay_is_off_by_default_and_never_touches_old_profiles(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    agent = AdvancedAgent(config, force_offline=True)
    agent.reply("u", "t1", "Mình nuôi con mèo tên Mun.")
    for turn in range(2, 40):
        agent.reply("u", f"t{turn}", "Hôm nay trời đẹp.")
    assert "pet" in agent.profile_store.facts("u")
    assert not agent.profile_store.meta_path("u").exists()

    # decay ignores facts it has no metadata for (e.g. a hand-written profile)
    store = UserProfileStore(tmp_path / "manual")
    store.write_text("v", "- Thú cưng: mèo tên Mun\n")
    assert store.decay("v", half_life=1) == []


# --- B3 (live path, exercised with a fake chat function: no network, no key) ------------------
class FakeChat:
    def __init__(self, fail: bool = False) -> None:
        self.calls: list[tuple[str, list[dict[str, str]]]] = []
        self.fail = fail

    def __call__(self, system: str, messages: list[dict[str, str]]) -> str:
        if self.fail:
            raise RuntimeError("simulated outage")
        self.calls.append((system, [dict(m) for m in messages]))
        return "Câu trả lời từ model."


def test_live_advanced_sends_profile_and_summary_in_system_prompt(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    AdvancedAgent(config, force_offline=True).reply("u", "learn", "Mình tên là Lan Anh, mình ở Huế.")
    chat = FakeChat()
    agent = AdvancedAgent(config, force_offline=False, live_chat=chat)
    result = agent.reply("u", "fresh", "Mình tên gì?")
    system, messages = chat.calls[-1]
    assert result["mode"] == "live" and result["response"] == "Câu trả lời từ model."
    assert "Lan Anh" in system and "Huế" in system  # persistent memory reaches the real model
    assert messages == [{"role": "user", "content": "Mình tên gì?"}]  # fresh thread: no history leaks
    assert agent.prompt_token_usage("fresh") >= estimate_tokens(system)


def test_live_baseline_sees_only_its_thread_and_force_offline_wins(tmp_path: Path) -> None:
    from agent_baseline import BaselineAgent

    chat = FakeChat()
    baseline = BaselineAgent(make_config(tmp_path), force_offline=False, live_chat=chat)
    baseline.reply("u", "a", "Mình tên là Lan.")
    baseline.reply("u", "b", "Mình tên gì?")
    assert [m["content"] for m in chat.calls[-1][1]] == ["Mình tên gì?"]
    assert BaselineAgent(make_config(tmp_path), force_offline=True, live_chat=chat).live_chat is None


def test_live_outage_falls_back_to_offline_answer(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    agent = AdvancedAgent(config, force_offline=False, live_chat=FakeChat(fail=True))
    agent.reply("u", "t", "Mình tên là Lan Anh.")
    result = agent.reply("u", "t2", "Mình tên gì?")
    assert result["mode"] == "live-fallback" and "Lan Anh" in result["response"]
    assert agent.live_failures == 2


def test_alternate_turns_for_converse() -> None:
    from agent_advanced import _alternate

    turns = _alternate([
        {"role": "assistant", "content": "a0"},
        {"role": "user", "content": "u1"},
        {"role": "user", "content": "u2"},
        {"role": "assistant", "content": "a1"},
    ])
    assert turns == [{"role": "user", "content": "u1\nu2"}, {"role": "assistant", "content": "a1"}]

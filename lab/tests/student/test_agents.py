from __future__ import annotations

from pathlib import Path

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import UserProfileStore, estimate_tokens


def make_config(tmp_path: Path):
    """Isolated offline config: state lives in tmp_path and compaction triggers quickly."""

    config = load_config(tmp_path)
    config.state_dir = tmp_path / "state"
    config.compact_threshold_tokens = 80
    config.compact_keep_messages = 2
    return config


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    store = UserProfileStore(tmp_path / "profiles")
    assert store.read_text("u1") == ""
    assert store.file_size("u1") == 0

    path = store.write_text("u1", "- Tên: An\n- Nơi ở hiện tại: Huế\n")
    assert path.name == "User.md" and path.exists()
    assert store.read_text("u1") == "- Tên: An\n- Nơi ở hiện tại: Huế\n"

    assert store.edit_text("u1", "Huế", "Đà Lạt") is True
    assert store.read_text("u1") == "- Tên: An\n- Nơi ở hiện tại: Đà Lạt\n"
    assert store.edit_text("u1", "không có chuỗi này", "x") is False
    assert store.read_text("u1") == "- Tên: An\n- Nơi ở hiện tại: Đà Lạt\n"

    # only the first occurrence is replaced, and other users keep their own file
    store.write_text("u2", "a a a")
    assert store.edit_text("u2", "a", "b") is True
    assert store.read_text("u2") == "b a a"
    assert store.read_text("u1").startswith("- Tên: An")
    assert store.file_size("u1") == len(store.read_text("u1").encode("utf-8"))


def test_compact_trigger(tmp_path: Path) -> None:
    agent = AdvancedAgent(make_config(tmp_path), force_offline=True)
    agent.reply("u", "t", "Mình tên là Ngọc An.")
    assert agent.compaction_count("t") == 0  # short thread: nothing to compact yet

    for index in range(8):
        agent.reply("u", "t", ("Bối cảnh kỹ thuật dài để ép compact. " * 6) + str(index))

    context = agent.compact_memory.context("t")
    assert agent.compaction_count("t") >= 1
    assert len(context["messages"]) <= 3  # keep_messages=2, plus at most the newest assistant reply
    assert "Ngọc An" in context["summary"]  # the early fact survives compaction
    assert context["messages"][-1]["role"] == "assistant"
    assert agent.compaction_count("other-thread") == 0


def test_cross_session_recall(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    advanced = AdvancedAgent(config, force_offline=True)
    baseline = BaselineAgent(config, force_offline=True)
    for agent in (advanced, baseline):
        agent.reply("u", "day1", "Mình tên là Lan Anh. Mình đang sống ở Nha Trang.")

    # brand-new Advanced instance + brand-new thread reads the persisted User.md
    restarted = AdvancedAgent(config, force_offline=True)
    answer = restarted.reply("u", "day2", "Tên mình và nơi mình đang sống là gì?")["response"]
    assert "Lan Anh" in answer and "Nha Trang" in answer

    forgot = baseline.reply("u", "day2", "Tên mình và nơi mình đang sống là gì?")["response"]
    assert "Lan Anh" not in forgot and "Nha Trang" not in forgot
    assert baseline.memory_file_size("u") == 0
    assert restarted.memory_file_size("u") > 0

    # a correction replaces the old value, and a question mentioning the old value does not
    restarted.reply("u", "day2", "Mình không còn ở Nha Trang, giờ mình chuyển sang sống ở Huế.")
    restarted.reply("u", "day2", "Mình có sống ở Nha Trang không?")
    final = restarted.reply("u", "day3", "Mình đang ở đâu?")["response"]
    assert "Huế" in final and "Nha Trang" not in final


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    baseline = BaselineAgent(config, force_offline=True)
    advanced = AdvancedAgent(config, force_offline=True)
    for index in range(30):
        text = ("Tin tức kỹ thuật dài về một hệ thống phần mềm. " * 8) + str(index)
        baseline.reply("reader", "long", text)
        advanced.reply("reader", "long", text)

    assert advanced.compaction_count("long") > 0
    assert baseline.compaction_count("long") == 0
    base_prompt, adv_prompt = baseline.prompt_token_usage("long"), advanced.prompt_token_usage("long")
    assert 0 < adv_prompt < base_prompt / 2  # baseline re-reads full history, advanced a bounded context

    # conversation tokens are counted once per message, so both agents stay comparable
    first = "Tin tức kỹ thuật dài về một hệ thống phần mềm. " * 8 + "0"
    assert advanced.token_usage("long") >= 30 * estimate_tokens(first)
    assert abs(advanced.token_usage("long") - baseline.token_usage("long")) < 0.02 * baseline.token_usage("long")


def test_extraction_generalises_beyond_dataset_phrasing() -> None:
    """Different pronouns, Vietnamese job titles, move verbs, unknown cities, jokes and venues."""

    from memory_store import extract_profile_updates as extract

    assert extract("Tôi tên là Hùng.") == {"name": "Hùng"}
    assert extract("Em tên Mai, ở Cần Thơ.") == {"name": "Mai", "location": "Cần Thơ"}
    assert extract("Tôi sống ở Quảng Ngãi.")["location"] == "Quảng Ngãi"  # not in KNOWN_LOCATIONS
    assert extract("Mình đã chuyển từ Huế vào Sài Gòn.") == {"location": "Sài Gòn"}
    assert extract("Mình làm nghề giáo viên.") == {"profession": "giáo viên"}
    assert extract("Tôi không còn làm giáo viên, giờ tôi là lập trình viên.") == {"profession": "lập trình viên"}
    assert extract("Mình hay uống trà sữa.") == {"favorite_drink": "trà sữa"}
    assert extract("Mình nuôi con mèo tên Mun.") == {"pet": "mèo tên Mun"}
    # noise and non-facts must not become profile facts
    assert extract("Mình làm việc tại FPT.") == {}
    assert extract("Hà Nội chỉ là nơi mình đi công tác.") == {}
    assert extract("Mình ở Huế nhưng tuần sau bay ra Hà Nội họp.") == {"location": "Huế"}
    assert extract("Hiện tại mình làm nghề gì?") == {}


def test_name_without_the_word_ten_is_not_confused_with_a_job() -> None:
    from memory_store import extract_profile_updates as extract

    assert extract("Mình là Hùng.") == {"name": "Hùng"}
    assert extract("Gọi mình là Hùng Nguyễn nhé.") == {"name": "Hùng Nguyễn"}
    assert extract("Mình là Product Manager.") == {"profession": "Product Manager"}
    assert extract("Mình là sinh viên.") == {"profession": "sinh viên"}


def test_facts_about_other_people_and_dislikes_are_not_user_facts(tmp_path: Path) -> None:
    from memory_store import extract_profile_updates as extract

    assert extract("Sếp mình tên là Minh.") == {}
    assert extract("Bạn mình sống ở Hà Nội.") == {}
    assert extract("Vợ mình làm giáo viên, còn mình làm kỹ sư phần mềm.") == {"profession": "kỹ sư phần mềm"}
    assert extract("Mình không thích cà phê.") == {}
    assert extract("Mình thích Python nhưng ghét Java.") == {"interests": "Python"}
    assert extract("Mình tên Lan chứ không phải Lam.") == {"name": "Lan"}

    # end to end: talking about a colleague must not overwrite the user's own profile
    agent = AdvancedAgent(make_config(tmp_path), force_offline=True)
    agent.reply("u", "t", "Mình tên là Lan Anh, mình ở Huế.")
    agent.reply("u", "t", "Đồng nghiệp mình tên là Tuấn, sống ở Hà Nội.")
    answer = agent.reply("u", "fresh", "Mình tên gì và ở đâu?")["response"]
    assert "Lan Anh" in answer and "Huế" in answer
    assert "Tuấn" not in answer and "Hà Nội" not in answer

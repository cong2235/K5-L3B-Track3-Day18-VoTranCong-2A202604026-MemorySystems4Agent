"""Bonus B1 (confidence threshold) and B2 (memory decay): before/after evidence, fully offline.

Run from the repo root:  python lab/src/bonus_eval.py
"""

from __future__ import annotations

import sys
import tempfile
from dataclasses import replace
from pathlib import Path

from tabulate import tabulate

from agent_advanced import AdvancedAgent
from config import load_config
from memory_store import extract_confident_updates, extract_scored_updates

# --- B1 ------------------------------------------------------------------------------------
# (message, expected: should the extracted fact be stored?)
B1_CASES = [
    ("Mình tên là Lan.", True),
    ("Mình đang sống ở Huế.", True),
    ("Mình đang làm backend engineer.", True),
    ("Đồ uống yêu thích của mình là trà đào.", True),
    ("Gọi mình là Hùng nhé.", True),  # weaker phrasing, still a true fact (confidence 0.75)
    ("Mình nuôi con mèo tên Mun.", True),  # no explicit marker (confidence 0.75)
    ("Hình như mình đang sống ở Huế.", False),
    ("Có lẽ mình sẽ chuyển sang product manager.", False),
    ("Nếu mình sống ở Hà Nội thì tiện hơn.", False),
    ("Mình dự định chuyển về Đà Lạt.", False),
    ("Chắc là mình thích uống trà sữa.", False),
]
B1_THRESHOLDS = (0.0, 0.7, 0.95)


def run_b1() -> str:
    rows = []
    for threshold in B1_THRESHOLDS:
        kept_true = kept_false = 0
        for message, should_store in B1_CASES:
            stored = bool(extract_confident_updates(message, threshold))
            if stored and should_store:
                kept_true += 1
            elif stored:
                kept_false += 1
        total_true = sum(1 for _, ok in B1_CASES if ok)
        total_false = len(B1_CASES) - total_true
        rows.append([threshold, f"{kept_true}/{total_true}", f"{kept_false}/{total_false}"])
    detail = [[m, [round(c, 2) for _, _, c in extract_scored_updates(m)], ok] for m, ok in B1_CASES]
    return (
        "## B1 — confidence threshold (extraction level)\n\n"
        + tabulate(rows, headers=["Threshold", "True facts stored", "False facts stored"], tablefmt="github")
        + "\n\nPer-message confidence:\n\n"
        + tabulate(detail, headers=["Message", "Confidence", "Should store"], tablefmt="github")
    )


def run_b1_end_to_end(config) -> str:
    rows = []
    for threshold in (0.0, 0.7):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = replace(config, state_dir=Path(tmp), confidence_threshold=threshold)
            agent = AdvancedAgent(cfg, force_offline=True)
            agent.reply("u", "learn", "Mình đang sống ở Huế.")
            agent.reply("u", "learn", "Hình như mình sắp chuyển về Đà Lạt.")
            answer = agent.reply("u", "fresh", "Hiện tại mình đang ở đâu?")["response"]
        rows.append([threshold, answer])
    return (
        "\n\n## B1 — end to end (\"đang sống ở Huế\" then hedged \"hình như sắp chuyển về Đà Lạt\")\n\n"
        + tabulate(rows, headers=["Threshold", "Answer in a fresh thread"], tablefmt="github")
    )


# --- B2 ------------------------------------------------------------------------------------
QUESTION_TURN = 30
ASK = "Tên mình, sở thích của mình và thú cưng mình nuôi là gì?"


def _timeline() -> dict[int, str]:
    plan = {turn: "Hôm nay trời đẹp, mình đi làm bình thường." for turn in range(1, QUESTION_TURN)}
    plan[1] = "Mình tên là Lan. Mình thích Python. Mình nuôi con mèo tên Mun."
    for turn in (5, 9, 13):
        plan[turn] = "Mình thích Python."  # repeated: the interest is reinforced, the pet is not
    plan[QUESTION_TURN] = ASK
    return plan


def run_b2(config) -> str:
    rows = []
    for half_life in (None, 20, 10, 5):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = replace(config, state_dir=Path(tmp))
            agent = AdvancedAgent(cfg, force_offline=True, decay_half_life=half_life)
            answer = ""
            for turn, message in sorted(_timeline().items()):
                answer = agent.reply("u", f"t{turn}", message)["response"]
            size = agent.memory_file_size("u")
        rows.append(
            [
                half_life or "off",
                "yes" if "Lan" in answer else "no",
                "yes" if "Python" in answer else "no",
                "yes" if "Mun" in answer else "no",
                size,
            ]
        )
    return (
        f"\n\n## B2 — memory decay (30-turn timeline; Python repeated at turns 1,5,9,13; pet stated once at turn 1)\n\n"
        + tabulate(
            rows,
            headers=["Half-life (turns)", "Name recalled", "Python recalled", "Pet 'Mun' recalled", "User.md bytes"],
            tablefmt="github",
        )
        + "\n\nThe pet is still true, so every 'no' in the pet column is a fact forgotten by silence (the risk of decay)."
    )


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    config = load_config(Path(__file__).resolve().parents[2])
    print(run_b1() + run_b1_end_to_end(config) + run_b2(config))


if __name__ == "__main__":
    main()

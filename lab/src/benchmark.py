from __future__ import annotations

import json
import sys
import tempfile
import unicodedata
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from tabulate import tabulate

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config


@dataclass
class BenchmarkRow:
    agent_name: str
    agent_tokens_only: int
    prompt_tokens_processed: int
    recall_score: float
    response_quality: float
    memory_growth_bytes: int
    compactions: int


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").casefold()


def load_conversations(path: Path) -> list[dict[str, Any]]:
    """Read a JSON list of conversations (`id`, `user_id`, `turns`, `recall_questions`)."""

    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def _found_ratio(answer: str, expected: list[str]) -> float:
    if not expected:
        return 0.0
    text = _norm(answer)
    return sum(_norm(item) in text for item in expected) / len(expected)


def recall_points(answer: str, expected: list[str]) -> float:
    """1 when every expected string appears (NFC + casefold), 0.5 when some do, else 0."""

    ratio = _found_ratio(answer, expected)
    if ratio == 1.0:
        return 1.0
    return 0.5 if ratio > 0 else 0.0


def heuristic_quality(answer: str, expected: list[str]) -> float:
    """Offline quality in [0, 5]:  5 * (0.7 * coverage + 0.3 * concision).

    coverage = fraction of expected strings present (finer than recall's 0/0.5/1 tiers);
    concision = 1 when the answer has <= 40 words, otherwise 40 / word_count.
    Empty answers or empty `expected` score 0. This only measures string coverage and brevity,
    not semantic correctness (e.g. an answer listing old and new facts is not penalised).
    """

    words = len((answer or "").split())
    if not words or not expected:
        return 0.0
    concision = min(1.0, 40 / words)
    return round(5 * (0.7 * _found_ratio(answer, expected) + 0.3 * concision), 3)


def run_agent_benchmark(agent_name: str, agent, conversations: list[dict[str, Any]], config) -> BenchmarkRow:
    """Run all conversations: train thread, then one fresh thread per recall question.

    Token / prompt / compaction counters are summed over training AND recall threads; memory
    growth is the profile size of every user after the suite minus before. `expected_contains`
    is only used by the scoring functions, never passed to the agent.
    """

    users = sorted({conv["user_id"] for conv in conversations})
    size_before = sum(agent.memory_file_size(user) for user in users)
    threads: list[str] = []
    recall_scores: list[float] = []
    quality_scores: list[float] = []

    for conv in conversations:
        user_id = conv["user_id"]
        train_thread = f"{conv['id']}::train"
        threads.append(train_thread)
        for turn in conv["turns"]:
            agent.reply(user_id, train_thread, turn)
        for index, item in enumerate(conv.get("recall_questions", [])):
            recall_thread = f"{conv['id']}::recall-{index}"
            threads.append(recall_thread)
            answer = agent.reply(user_id, recall_thread, item["question"])["response"]
            expected = item["expected_contains"]
            recall_scores.append(recall_points(answer, expected))
            quality_scores.append(heuristic_quality(answer, expected))

    size_after = sum(agent.memory_file_size(user) for user in users)
    count = max(1, len(recall_scores))
    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=sum(agent.token_usage(t) for t in threads),
        prompt_tokens_processed=sum(agent.prompt_token_usage(t) for t in threads),
        recall_score=sum(recall_scores) / count,
        response_quality=sum(quality_scores) / count,
        memory_growth_bytes=size_after - size_before,
        compactions=sum(agent.compaction_count(t) for t in threads),
    )


def format_rows(rows: list[BenchmarkRow]) -> str:
    headers = [
        "Agent",
        "Agent tokens only",
        "Prompt tokens processed",
        "Cross-session recall",
        "Response quality",
        "Memory growth (bytes)",
        "Compactions",
    ]
    table = [
        [
            row.agent_name,
            row.agent_tokens_only,
            row.prompt_tokens_processed,
            f"{row.recall_score:.2f}",
            f"{row.response_quality:.2f}",
            row.memory_growth_bytes,
            row.compactions,
        ]
        for row in rows
    ]
    return tabulate(table, headers=headers, tablefmt="github")


def _run_suite(title: str, path: Path, config) -> None:
    conversations = load_conversations(path)
    turns = sum(len(c["turns"]) for c in conversations)
    recalls = sum(len(c.get("recall_questions", [])) for c in conversations)
    rows = []
    for name, factory in (("Baseline", BaselineAgent), ("Advanced", AdvancedAgent)):
        with tempfile.TemporaryDirectory() as tmp:  # clean state for every agent and suite
            suite_config = replace(config, state_dir=Path(tmp))
            agent = factory(suite_config, force_offline=True)
            rows.append(run_agent_benchmark(name, agent, conversations, suite_config))
    print(f"\n## {title} ({len(conversations)} conversations, {turns} turns, {recalls} recall questions)\n")
    print(format_rows(rows))


def main() -> None:
    """Run the Standard and Long-Context Stress suites for Baseline vs Advanced (offline)."""

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    config = load_config(Path(__file__).resolve().parents[2])
    data_dir = config.base_dir / "lab/raw-data"
    _run_suite("Standard benchmark", data_dir / "conversations.json", config)
    _run_suite("Long-context stress benchmark", data_dir / "advanced_long_context.json", config)


if __name__ == "__main__":
    main()

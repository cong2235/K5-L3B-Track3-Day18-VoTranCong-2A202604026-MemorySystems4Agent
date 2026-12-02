"""Bonus B3: run the same two benchmark suites with a real model (Amazon Bedrock) and compare to offline.

Usage (from repo root; credentials stay outside the repo):
    pip install boto3
    python lab/src/live_eval.py --env-file D:/path/to/.env      # file with AWS_ACCESS_KEY_ID, ...
Only the model id, region and aggregate numbers are printed; keys are never printed or written.
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
import time
from dataclasses import replace
from pathlib import Path

from tabulate import tabulate

import benchmark
from agent_advanced import AdvancedAgent, BedrockChat
from agent_baseline import BaselineAgent
from config import load_config

# Assumed on-demand price for Claude Haiku 4.5 (USD per million tokens). Check the current AWS price list.
PRICE_INPUT_PER_MTOK = 1.0
PRICE_OUTPUT_PER_MTOK = 5.0


class Recorder:
    """Delegates to an agent and keeps the recall answers so they can be read next to the scores."""

    def __init__(self, agent) -> None:
        self.agent = agent
        self.recalls: list[tuple[str, str, str]] = []
        self.modes: dict[str, int] = {}

    def reply(self, user_id: str, thread_id: str, message: str):
        result = self.agent.reply(user_id, thread_id, message)
        self.modes[result.get("mode", "?")] = self.modes.get(result.get("mode", "?"), 0) + 1
        if "::recall" in thread_id:
            self.recalls.append((thread_id, message, result["response"]))
        return result

    def __getattr__(self, name):
        return getattr(self.agent, name)


def run_suite(title: str, path: Path, config, model_id: str | None) -> tuple[str, list[dict]]:
    conversations = benchmark.load_conversations(path)
    expected = {
        f"{c['id']}::recall-{i}": q["expected_contains"]
        for c in conversations
        for i, q in enumerate(c.get("recall_questions", []))
    }
    rows, usage, samples = [], [], []
    for name, factory, live in (
        ("Baseline offline", BaselineAgent, False),
        ("Advanced offline", AdvancedAgent, False),
        ("Baseline live", BaselineAgent, True),
        ("Advanced live", AdvancedAgent, True),
    ):
        with tempfile.TemporaryDirectory() as tmp:
            suite_config = replace(config, state_dir=Path(tmp))
            chat = BedrockChat(model_id=model_id) if live else None
            agent = Recorder(factory(suite_config, force_offline=not live, live_chat=chat))
            started = time.time()
            rows.append(benchmark.run_agent_benchmark(name, agent, conversations, suite_config))
            if live:
                cost = chat.input_tokens / 1e6 * PRICE_INPUT_PER_MTOK + chat.output_tokens / 1e6 * PRICE_OUTPUT_PER_MTOK
                usage.append([name, chat.calls, agent.live_failures, chat.input_tokens, chat.output_tokens,
                              f"{cost:.4f}", f"{time.time() - started:.0f}s", agent.modes])
                for thread_id, question, answer in agent.recalls:
                    samples.append({"agent": name, "question": question, "answer": answer,
                                    "points": benchmark.recall_points(answer, expected[thread_id]),
                                    "expected": expected[thread_id]})
    text = (
        f"\n## {title}\n\n" + benchmark.format_rows(rows)
        + "\n\nReal Bedrock usage:\n\n"
        + tabulate(usage, headers=["Agent", "API calls", "Fallbacks", "Input tokens", "Output tokens",
                                   "Est. cost (USD)", "Wall time", "Modes"], tablefmt="github")
    )
    return text, samples


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--env-file", help="dotenv file with AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY / AWS_DEFAULT_REGION")
    parser.add_argument("--model-id", default=None)
    args = parser.parse_args()
    if args.env_file:
        from dotenv import load_dotenv

        load_dotenv(args.env_file, override=False)
    if not os.getenv("AWS_ACCESS_KEY_ID"):
        raise SystemExit("AWS credentials not found in the environment; pass --env-file.")

    config = load_config(Path(__file__).resolve().parents[2])
    model_id = args.model_id or os.getenv("BEDROCK_MODEL_ID") or "global.anthropic.claude-haiku-4-5-20251001-v1:0"
    print(f"# Live run — Amazon Bedrock, model `{model_id}`, region `{os.getenv('AWS_DEFAULT_REGION') or 'ap-southeast-2'}`")
    print(f"Assumed price: ${PRICE_INPUT_PER_MTOK}/MTok input, ${PRICE_OUTPUT_PER_MTOK}/MTok output; temperature 0, maxTokens 300.")
    print("Memory layers (extraction, User.md, compaction) are the same code as offline; only the answer generator changes.")
    data = config.base_dir / "lab/raw-data"
    all_samples = []
    for title, file in (("Standard", "conversations.json"), ("Long-context stress", "advanced_long_context.json")):
        text, samples = run_suite(title, data / file, config, model_id)
        print(text)
        all_samples += samples
    print("\n## Live recall answers\n")
    for s in all_samples:
        answer = " ".join(s["answer"].split())
        print(f"- [{s['agent']}] {s['points']} — Q: {s['question']}\n  A: {answer}\n  expected: {s['expected']}")


if __name__ == "__main__":
    main()

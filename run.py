#!/usr/bin/env python3
"""
PolicyQA-AI – run.py

Entry point for the end-to-end question-answering pipeline.

Usage:
    python run.py --corpus ./corpus --questions ./questions.jsonl \
                  --out ./answers.jsonl --trace ./trace.jsonl

Environment:
    LLM_BASE_URL  – Base URL for Ollama server (default: http://localhost:11434)
    LLM_MODEL     – Ollama model name (default: gemma3:1b)
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from src.config import AppConfig
from src.pipeline import run_pipeline


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="PolicyQA-AI: Health insurance policy Q&A system"
    )
    parser.add_argument(
        "--corpus",
        type=Path,
        default=Path("corpus"),
        help="Path to the corpus directory (default: ./corpus)",
    )
    parser.add_argument(
        "--questions",
        type=Path,
        required=True,
        help="Path to questions JSONL file",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("answers.jsonl"),
        help="Output answers JSONL path (default: ./answers.jsonl)",
    )
    parser.add_argument(
        "--trace",
        type=Path,
        default=Path("trace.jsonl"),
        help="Output trace JSONL path (default: ./trace.jsonl)",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable verbose logging",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    log = logging.getLogger("run")

    if not args.corpus.is_dir():
        log.error("Corpus directory does not exist: %s", args.corpus)
        return 1
    if not args.questions.is_file():
        log.error("Questions file does not exist: %s", args.questions)
        return 1

    # Prevent overwriting the input questions file
    if args.out.resolve() == args.questions.resolve() or args.trace.resolve() == args.questions.resolve():
        log.error("Output path must not overwrite the input questions file.")
        return 1

    config = AppConfig(
        corpus_dir=args.corpus,
        questions_path=args.questions,
        output_path=args.out,
        trace_path=args.trace,
    )

    summary = run_pipeline(config)
    print(
        f"Done: {summary.total_questions} questions | "
        f"answered={summary.succeeded} | abstained={summary.abstained} | "
        f"failed={summary.failed} | model_calls={summary.total_model_calls} | "
        f"elapsed={summary.total_seconds:.2f}s"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Download CoQA and convert selected source stories to Cloud JSONL.

The downloaded corpus contains multiple source collections with different terms.
The default source filter is Wikipedia; review the data attribution notes and the
current upstream terms before training or sharing derived artifacts.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

DATA_URL = "https://stanfordnlp.github.io/coqa/coqa-train-v1.0.json"
USER_AGENT = "Cloud-AI-CoQA-downloader/1.0 (dataset conversion utility)"


def fetch_dataset(cache_path: Path, force: bool = False) -> Path:
    if cache_path.exists() and not force:
        print(f"Using cached dataset: {cache_path}")
        return cache_path

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(DATA_URL, headers={"User-Agent": USER_AGENT})
    temporary_path = cache_path.with_suffix(cache_path.suffix + ".part")
    try:
        print(f"Downloading CoQA training data from {DATA_URL}")
        with urllib.request.urlopen(request, timeout=60) as response, temporary_path.open("wb") as output:
            while chunk := response.read(1024 * 1024):
                output.write(chunk)
        temporary_path.replace(cache_path)
    except (OSError, urllib.error.URLError) as error:
        temporary_path.unlink(missing_ok=True)
        raise RuntimeError(f"Could not download CoQA dataset: {error}") from error
    return cache_path


def answer_context(story: str, answer: dict[str, Any], max_chars: int) -> str:
    if not story or max_chars <= 0:
        return ""
    span_start = answer.get("span_start")
    if isinstance(span_start, int) and span_start >= 0:
        start = max(0, span_start - max_chars // 3)
        if start + max_chars > len(story):
            start = max(0, len(story) - max_chars)
    else:
        start = 0
    return " ".join(story[start : start + max_chars].split())


def convert_dataset(
    source_path: Path,
    output_path: Path,
    sources: set[str],
    max_examples: int | None,
    context_chars: int,
) -> int:
    try:
        with source_path.open("r", encoding="utf-8") as source_file:
            dataset = json.load(source_file)
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(f"Could not read dataset JSON at {source_path}: {error}") from error

    stories = dataset.get("data") if isinstance(dataset, dict) else None
    if not isinstance(stories, list):
        raise RuntimeError("Unexpected CoQA format: expected a top-level 'data' list")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with output_path.open("w", encoding="utf-8") as destination:
        for story_record in stories:
            if not isinstance(story_record, dict):
                continue
            source_name = str(story_record.get("source", "unknown")).strip().lower()
            if source_name not in sources:
                continue
            story = str(story_record.get("story", "")).strip()
            story_id = str(story_record.get("id", "unknown"))
            questions = story_record.get("questions", [])
            answers = story_record.get("answers", [])
            for question, answer in zip(questions, answers):
                if not isinstance(question, dict) or not isinstance(answer, dict):
                    continue
                question_text = str(question.get("input_text", "")).strip()
                answer_text = str(answer.get("input_text", "")).strip()
                if not question_text or not answer_text:
                    continue
                context = answer_context(story, answer, context_chars)
                user_text = f"Source: {source_name} story {story_id}\nContext: {context}\nQuestion: {question_text}"
                row = {"user": user_text, "assistant": answer_text}
                destination.write(json.dumps(row, ensure_ascii=False) + "\n")
                written += 1
                if max_examples is not None and written >= max_examples:
                    return written
    if written == 0:
        raise RuntimeError(
            "No examples were written. Check --sources; available source names in CoQA include "
            "wikipedia, gutenberg, cnn, mctest, and race."
        )
    return written


def main() -> int:
    parser = argparse.ArgumentParser(description="Download and convert CoQA training examples for Cloud.")
    parser.add_argument("--output", type=Path, default=Path("data/coqa-wikipedia.jsonl"))
    parser.add_argument("--cache", type=Path, default=Path("data/downloads/coqa-train-v1.0.json"))
    parser.add_argument(
        "--sources",
        default="wikipedia",
        help="comma-separated CoQA sources to include (default: wikipedia); verify each source's terms first",
    )
    parser.add_argument("--max-examples", type=int, default=None, help="optional cap, useful for a quick test")
    parser.add_argument("--context-chars", type=int, default=800, help="maximum story excerpt length per example")
    parser.add_argument("--force-download", action="store_true", help="download again instead of using the cache")
    args = parser.parse_args()
    if args.max_examples is not None and args.max_examples < 1:
        parser.error("--max-examples must be positive")
    if args.context_chars < 1:
        parser.error("--context-chars must be positive")
    sources = {part.strip().lower() for part in args.sources.split(",") if part.strip()}
    if not sources:
        parser.error("--sources must contain at least one source name")

    try:
        dataset_path = fetch_dataset(args.cache, force=args.force_download)
        count = convert_dataset(dataset_path, args.output, sources, args.max_examples, args.context_chars)
    except RuntimeError as error:
        print(error, file=sys.stderr)
        return 1
    print(f"Wrote {count:,} examples from {', '.join(sorted(sources))} to {args.output}")
    print("Review data/ATTRIBUTION.md and the current source licenses before use or redistribution.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

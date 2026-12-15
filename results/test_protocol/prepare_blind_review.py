"""Prepare a fixed, blinded Ergotts review sheet from saved raw responses."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Any, Dict, List


ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
EVAL_PATH = ROOT / "data" / "processed" / "eval_extract.jsonl"
SAMPLE_PATH = HERE / "ergotts_manual_review_sample_seed43.jsonl"
SAMPLE_SIZE = 100
SEED = 43
CONDITIONS = (
    "adapter_zero_shot",
    "adapter_few_shot",
    "base_few_shot",
)


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def example_hash(example_id: str) -> str:
    return hashlib.sha256(example_id.encode("utf-8")).hexdigest()[:16]


def create_sample() -> None:
    rows = [
        row
        for row in load_jsonl(EVAL_PATH)
        if row.get("split") == "ergotts_test"
    ]
    if len(rows) < SAMPLE_SIZE:
        raise ValueError(
            f"Need at least {SAMPLE_SIZE} Ergotts test rows; found {len(rows)}."
        )
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Ergotts test IDs are not unique.")
    selected = random.Random(SEED).sample(
        sorted(rows, key=lambda row: row["id"]),
        SAMPLE_SIZE,
    )
    output = [
        {
            "review_id": f"ER-{index:03d}",
            "example_id_sha256": example_hash(row["id"]),
        }
        for index, row in enumerate(selected, 1)
    ]
    SAMPLE_PATH.write_text(
        "".join(
            json.dumps(row, sort_keys=True) + "\n"
            for row in output
        ),
        encoding="utf-8",
        newline="\n",
    )
    print(
        json.dumps(
            {
                "sample_size": len(output),
                "seed": SEED,
                "source_split": "ergotts_test",
                "contains_model_labels": False,
                "sample_path": str(SAMPLE_PATH),
            },
            indent=2,
            sort_keys=True,
        )
    )


def prompt_text(row: Dict[str, Any]) -> str:
    messages = row.get("messages", [])
    if not messages or not isinstance(messages[0].get("content"), str):
        raise ValueError(f"Missing prompt for example {row.get('id')}.")
    return messages[0]["content"]


def assemble_review(run_dir: Path) -> None:
    run_dir = run_dir.resolve()
    try:
        run_dir.relative_to(HERE.resolve())
    except ValueError as exc:
        raise ValueError("Run directory must be inside results/test_protocol/.") from exc

    sample = load_jsonl(SAMPLE_PATH)
    source_rows = {
        example_hash(row["id"]): row
        for row in load_jsonl(EVAL_PATH)
        if row.get("split") == "ergotts_test"
    }
    if len(sample) != SAMPLE_SIZE:
        raise ValueError("The fixed review sample is missing or incomplete.")
    if any(row["example_id_sha256"] not in source_rows for row in sample):
        raise ValueError("The sample does not match the current Ergotts test.")

    raw_path = run_dir / "raw_responses.jsonl"
    if not raw_path.is_file():
        raise FileNotFoundError(f"Raw response file not found: {raw_path}")
    raw_by_id: Dict[str, Dict[str, str]] = {}
    for row in load_jsonl(raw_path):
        if row.get("task") != "extract" or row.get("stage") != "task_eval":
            continue
        example_id = row.get("example_id")
        condition = row.get("condition")
        if example_id not in source_rows or condition not in CONDITIONS:
            continue
        responses = raw_by_id.setdefault(example_id, {})
        previous = responses.get(condition)
        if previous is not None and previous != row.get("response"):
            raise ValueError(
                f"Conflicting raw responses for {example_id}/{condition}."
            )
        responses[condition] = row["response"]

    missing = [
        row["example_id_sha256"]
        for row in sample
        if set(raw_by_id.get(row["example_id_sha256"], {})) != set(CONDITIONS)
    ]
    if missing:
        raise ValueError(
            f"Missing one or more condition responses for {len(missing)} sampled rows."
        )

    blind_rows = []
    key_rows = []
    for sample_row in sample:
        example_id = sample_row["example_id_sha256"]
        condition_responses = raw_by_id[example_id]
        labels = ["A", "B", "C"]
        random.Random(
            SEED + int(example_id[:8], 16)
        ).shuffle(labels)
        assignment = dict(zip(labels, CONDITIONS))
        blind_rows.append(
            {
                "review_id": sample_row["review_id"],
                "source_text": prompt_text(source_rows[example_id]),
                "responses": {
                    label: condition_responses[condition]
                    for label, condition in assignment.items()
                },
                "review_fields": {
                    "best_response": "",
                    "comments": "",
                },
            }
        )
        key_rows.append(
            {
                "review_id": sample_row["review_id"],
                "example_id_sha256": example_id,
                "condition_by_label": assignment,
            }
        )

    blind_path = HERE / "ergotts_manual_review_blind_seed43.jsonl"
    key_path = HERE / "ergotts_manual_review_key_seed43.json"
    if blind_path.exists() or key_path.exists():
        raise FileExistsError(
            "Blind-review outputs already exist; refusing to overwrite them."
        )
    blind_path.write_text(
        "".join(
            json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
            for row in blind_rows
        ),
        encoding="utf-8",
        newline="\n",
    )
    key_path.write_text(
        json.dumps(key_rows, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(
        json.dumps(
            {
                "blind_sheet": str(blind_path),
                "answer_key": str(key_path),
                "review_rows": len(blind_rows),
                "condition_labels_hidden_in_sheet": True,
            },
            indent=2,
            sort_keys=True,
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--assemble",
        action="store_true",
        help="Create a blind sheet and separate key from a completed run.",
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        help="Completed run directory containing raw_responses.jsonl.",
    )
    args = parser.parse_args()
    if args.assemble:
        if args.run_dir is None:
            parser.error("--run-dir is required with --assemble.")
        assemble_review(args.run_dir)
    else:
        if args.run_dir is not None:
            parser.error("--run-dir is only valid with --assemble.")
        if SAMPLE_PATH.exists():
            raise FileExistsError(f"Refusing to overwrite {SAMPLE_PATH}.")
        create_sample()


if __name__ == "__main__":
    main()

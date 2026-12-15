"""Read-only exploratory re-evaluation of extract structural accuracy.

Writes only an exploratory JSON report under test_analysis.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

ROOT = Path(__file__).resolve().parents[4]
PROTOCOL = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
TEST_RUN = PROTOCOL / "test_run"
PROCESSED = ROOT / "data" / "processed"

sys.path.insert(0, str(ROOT))

import cnl
import logic_verifier as lv


CONDITIONS = ("adapter_zero_shot", "adapter_few_shot", "base_few_shot")
SPLITS = ("test_gen", "test_fallacy_heldout")
OUTPUT = HERE / "extract_cnl_normalization_exploratory.json"


def load_jsonl(path: Path) -> list[Dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def example_hash(example_id: str) -> str:
    return hashlib.sha256(example_id.encode("utf-8")).hexdigest()[:16]


def parse_json_object(text: str) -> Optional[Dict[str, Any]]:
    if not isinstance(text, str):
        return None
    start = text.find("{")
    if start < 0:
        return None
    try:
        value, _ = json.JSONDecoder().raw_decode(text[start:])
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


def valid_extract_payload(value: Any) -> bool:
    return (
        isinstance(value, dict)
        and isinstance(value.get("symbols"), dict)
        and bool(value["symbols"])
        and all(
            isinstance(key, str) and isinstance(item, str)
            for key, item in value["symbols"].items()
        )
        and isinstance(value.get("premises"), list)
        and bool(value["premises"])
        and all(isinstance(item, str) for item in value["premises"])
        and isinstance(value.get("conclusion"), str)
    )


def normalize_phrase(text: str) -> str:
    text = text.strip()
    if text.endswith("."):
        text = text[:-1].strip()
    return text


def normalize_payload(value: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "symbols": {
            key: normalize_phrase(text)
            for key, text in value["symbols"].items()
        },
        "premises": [
            normalize_phrase(text)
            for text in value["premises"]
        ],
        "conclusion": normalize_phrase(value["conclusion"]),
    }


def parse_cnl_extract(value: Dict[str, Any]) -> Tuple[list[str], str]:
    premises = [
        lv.fmt(cnl.parse_cnl(text, value["symbols"]))
        for text in value["premises"]
    ]
    conclusion = lv.fmt(
        cnl.parse_cnl(value["conclusion"], value["symbols"])
    )
    return premises, conclusion


def rename_formula(node: Tuple, mapping: Dict[str, str]) -> Tuple:
    if node[0] == "var":
        name = node[1]
        if name not in mapping:
            mapping[name] = f"v{len(mapping)}"
        return ("var", mapping[name])
    if node[0] == "not":
        return ("not", rename_formula(node[1], mapping))
    if node[0] in ("and", "or", "imp", "iff"):
        return (
            node[0],
            rename_formula(node[1], mapping),
            rename_formula(node[2], mapping),
        )
    return node


def argument_group_key(premises: list[str], conclusion: str) -> str:
    mapping: Dict[str, str] = {}
    renamed_premises = [
        lv.fmt(rename_formula(lv.parse_formula(item), mapping))
        for item in premises
    ]
    renamed_conclusion = lv.fmt(
        rename_formula(lv.parse_formula(conclusion), mapping)
    )
    payload = {
        "premises": sorted(renamed_premises),
        "conclusion": renamed_conclusion,
    }
    return json.dumps(
        payload,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )


def evaluate(
    response: str,
    expected_structure_key: str,
    *,
    normalize: bool,
) -> str:
    payload = parse_json_object(response)
    if payload is None:
        return "json_invalid"
    if not valid_extract_payload(payload):
        return "invalid_schema"

    if normalize:
        payload = normalize_payload(payload)

    try:
        premises, conclusion = parse_cnl_extract(payload)
    except cnl.CNLError:
        return "no_parseable_cnl"

    try:
        predicted_key = argument_group_key(premises, conclusion)
    except (lv.FormulaError, ValueError):
        return "canonicalization_error"

    if predicted_key == expected_structure_key:
        return "success"
    return "parseable_other_structure"


def main() -> None:
    records = load_jsonl(PROCESSED / "records.jsonl")
    record_by_hash = {
        example_hash(record["id"]): record
        for record in records
    }
    raw_rows = load_jsonl(TEST_RUN / "raw_responses.jsonl")

    report: Dict[str, Any] = {
        "label": "exploratorio, posterior al test",
        "normalization": {
            "strip_leading_and_trailing_whitespace": True,
            "remove_one_final_period": True,
            "fields": ["symbols values", "premises", "conclusion"],
        },
        "conditions": {},
    }

    for condition in CONDITIONS:
        condition_report: Dict[str, Any] = {}
        for split in SPLITS:
            rows = [
                row
                for row in raw_rows
                if row.get("condition") == condition
                and row.get("split") == split
                and row.get("task") == "extract"
                and row.get("stage") == "task_eval"
            ]
            if len(rows) != (220 if split == "test_gen" else 160):
                raise ValueError(
                    f"Unexpected row count for {condition}/{split}: {len(rows)}"
                )

            before_counts: Dict[str, int] = {}
            after_counts: Dict[str, int] = {}
            failure_ids: Dict[str, list[str]] = {}
            for row in rows:
                record = record_by_hash[row["example_id"]]
                expected_key = record["structure_key"]
                before = evaluate(
                    row["response"],
                    expected_key,
                    normalize=False,
                )
                after = evaluate(
                    row["response"],
                    expected_key,
                    normalize=True,
                )
                before_counts[before] = before_counts.get(before, 0) + 1
                after_counts[after] = after_counts.get(after, 0) + 1
                if after != "success":
                    failure_ids.setdefault(after, []).append(row["example_id"])

            split_report = {
                "rows": len(rows),
                "before": {
                    "hits": before_counts.get("success", 0),
                    "failures": len(rows) - before_counts.get("success", 0),
                },
                "after": {
                    "hits": after_counts.get("success", 0),
                    "failures": len(rows) - after_counts.get("success", 0),
                },
            }
            if condition == "base_few_shot":
                split_report["after_failure_categories"] = {
                    category: after_counts.get(category, 0)
                    for category in (
                        "json_invalid",
                        "no_parseable_cnl",
                        "parseable_other_structure",
                        "invalid_schema",
                    )
                }
                split_report["after_failure_ids"] = {
                    category: failure_ids.get(category, [])
                    for category in (
                        "json_invalid",
                        "no_parseable_cnl",
                        "parseable_other_structure",
                        "invalid_schema",
                    )
                }
            condition_report[split] = split_report
        report["conditions"][condition] = condition_report

    OUTPUT.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

"""Read-only exploratory analysis of test_run; writes only under test_analysis."""

from __future__ import annotations

import collections
import hashlib
import json
import random
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import sys

ROOT = Path(__file__).resolve().parents[4]
PROTOCOL = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
TEST_RUN = PROTOCOL / "test_run"
PROCESSED = ROOT / "data" / "processed"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(PROTOCOL))

import logic_verifier as lv
import evaluate_pipeline as ep


CONDITIONS = ("adapter_zero_shot", "adapter_few_shot", "base_few_shot")
ADAPTER_CONDITIONS = ("adapter_zero_shot", "adapter_few_shot")
ORIGINS = ("test_new", "ergotts_test", "test_gen", "heldout")
REVIEW_CONDITIONS = CONDITIONS
REVIEW_SEED = 43


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def example_hash(example_id: str) -> str:
    return sha256_text(example_id)[:16]


def first_json_object(text: str) -> Optional[Dict[str, Any]]:
    start = text.find("{")
    if start < 0:
        return None
    try:
        value, _ = json.JSONDecoder().raw_decode(text[start:])
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


def complete_json_objects(text: str) -> List[Dict[str, Any]]:
    result = []
    decoder = json.JSONDecoder()
    index = 0
    while True:
        start = text.find("{", index)
        if start < 0:
            break
        try:
            value, end = decoder.raw_decode(text[start:])
        except json.JSONDecodeError:
            index = start + 1
            continue
        if isinstance(value, dict):
            result.append(value)
        index = start + max(end, 1)
    return result


def extract_format_category(text: str) -> Tuple[str, bool]:
    objects = complete_json_objects(text)
    if len(objects) > 1:
        return "multiple_complete_objects", False
    if len(objects) == 1:
        obj = objects[0]
        start = text.find("{")
        decoder = json.JSONDecoder()
        _, end = decoder.raw_decode(text[start:])
        outside = (text[:start] + text[start + end :]).strip()
        category = "object_only" if not outside else "object_plus_text"
        schema_valid = (
            isinstance(obj.get("symbols"), dict)
            and isinstance(obj.get("premises"), list)
            and bool(obj["premises"])
            and all(isinstance(item, str) for item in obj["premises"])
            and isinstance(obj.get("conclusion"), str)
        )
        return category, schema_valid
    return "no_complete_object", False


def valid_countermodel(
    record: Dict[str, Any],
    countermodel: Any,
) -> Tuple[bool, str]:
    if not isinstance(countermodel, dict):
        return False, "no_parseable"
    expected_variables = set()
    for formula in record["premises_formal"]:
        expected_variables.update(lv.variables(lv.parse_formula(formula)))
    expected_variables.update(
        lv.variables(lv.parse_formula(record["conclusion_formal"]))
    )
    if set(countermodel) != expected_variables:
        return False, "no_parseable"
    if any(type(value) is not bool for value in countermodel.values()):
        return False, "no_parseable"
    try:
        premises = [
            lv.evaluate(lv.parse_formula(formula), countermodel)
            for formula in record["premises_formal"]
        ]
        conclusion = lv.evaluate(
            lv.parse_formula(record["conclusion_formal"]),
            countermodel,
        )
    except (lv.FormulaError, ValueError, TypeError):
        return False, "no_parseable"
    if not all(premises):
        return False, "premise_false"
    if conclusion:
        return False, "conclusion_true"
    return True, "verified"


def cluster_bootstrap_ci(
    successes: List[bool],
    clusters: List[str],
    seed: int,
) -> Dict[str, Any]:
    if not successes:
        return {
            "lower": None,
            "upper": None,
            "point": None,
            "clusters": 0,
            "n": 0,
        }
    grouped: Dict[str, List[bool]] = collections.defaultdict(list)
    for success, cluster in zip(successes, clusters):
        grouped[cluster].append(success)
    names = sorted(grouped)
    rng = random.Random(seed)
    draws = []
    for _ in range(5000):
        values = []
        for _ in range(len(names)):
            values.extend(grouped[rng.choice(names)])
        draws.append(sum(values) / len(values))
    draws.sort()
    point = sum(successes) / len(successes)
    return {
        "lower": draws[124],
        "upper": draws[4874],
        "point": point,
        "clusters": len(names),
        "n": len(successes),
    }


def group_seed(group: str) -> int:
    return int(hashlib.sha256(group.encode("utf-8")).hexdigest()[:8], 16)


def parse_prove_prompt(prompt: str) -> Tuple[List[str], str]:
    match = re.search(
        r"PREMISES:\s*\n(.*?)\nCONCLUSION:\s*\n(.+?)\s*$",
        prompt,
        flags=re.DOTALL,
    )
    if match is None:
        raise ValueError("Could not parse prove prompt.")
    premises = []
    for line in match.group(1).splitlines():
        item = re.match(r"\s*\d+\.\s*(.+?)\s*$", line)
        if item is None:
            raise ValueError("Could not parse prove premise.")
        premises.append(item.group(1))
    return premises, match.group(2).strip()


def write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def write_markdown(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8", newline="\n")


def build_metadata() -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    records = {
        row["id"]: row
        for row in load_jsonl(PROCESSED / "records.jsonl")
    }
    metadata: Dict[str, Dict[str, Any]] = {}
    for row in load_jsonl(PROCESSED / "eval_prove.jsonl"):
        record = records.get(row["id"])
        if record is None:
            raise ValueError(f"Missing record for eval_prove id {row['id']}")
        split = row["split"]
        if split == "val":
            continue
        origin = {
            "ergotts_test": "ergotts_test",
            "test_gen": "test_gen",
            "test_fallacy_heldout": "heldout",
        }.get(split)
        if origin is None:
            raise ValueError(f"Unknown prove split {split}")
        complexity = record.get("complexity")
        if not isinstance(complexity, dict):
            complexity = ep.formula_complexity(
                record["premises_formal"],
                record["conclusion_formal"],
            )
        metadata[example_hash(row["id"])] = {
            "id": row["id"],
            "origin": origin,
            "split": split,
            "kind": record.get("kind"),
            "structure_key": record.get("structure_key"),
            "fallacy_type": record.get("fallacy_type"),
            "complexity": complexity.get("bucket"),
            "heldout_fallacy": record.get("heldout_fallacy", False),
            "premises_formal": record.get("premises_formal", []),
            "conclusion_formal": record.get("conclusion_formal"),
        }
    for row in load_jsonl(PROTOCOL / "prove_test_seed43.jsonl"):
        premises, conclusion = parse_prove_prompt(
            row["messages"][0]["content"]
        )
        metadata[example_hash(row["id"])] = {
            "id": row["id"],
            "origin": "test_new",
            "split": row["split"],
            "kind": row["kind"],
            "structure_key": row["structure_key"],
            "fallacy_type": row.get("fallacy_type"),
            "complexity": row.get("complexity", {}).get("bucket"),
            "heldout_fallacy": row.get("heldout_fallacy", False),
            "premises_formal": premises,
            "conclusion_formal": conclusion,
        }
    if len(metadata) != len(set(metadata)):
        raise ValueError("Example hash collision.")
    return metadata, records


def load_run() -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    raw = load_jsonl(TEST_RUN / "raw_responses.jsonl")
    predictions = load_jsonl(TEST_RUN / "predictions.jsonl")
    return raw, predictions


def integrity(raw: List[Dict[str, Any]], predictions: List[Dict[str, Any]]) -> Dict[str, Any]:
    raw_full_lines = (TEST_RUN / "raw_responses.jsonl").read_text(
        encoding="utf-8"
    ).splitlines()
    raw_full_unique = len(set(raw_full_lines))
    duplicate_full_lines = len(raw_full_lines) - raw_full_unique
    generation_counter = collections.Counter(row["generation_id"] for row in raw)
    duplicate_generation_ids = sum(
        count - 1 for count in generation_counter.values() if count > 1
    )
    key_counter = collections.Counter(
        (
            row["condition"],
            row["task"],
            row["stage"],
            row["example_id"],
            row["prompt_sha256"],
            row["response_sha256"],
        )
        for row in raw
    )
    duplicate_response_keys = sum(
        count - 1 for count in key_counter.values() if count > 1
    )
    cache_hits = sum(bool(row.get("cache_hit")) for row in raw)
    cache_hit_by_condition = collections.Counter(
        row["condition"] for row in raw if row.get("cache_hit")
    )
    cache_hit_false_by_condition = collections.Counter(
        row["condition"] for row in raw if not row.get("cache_hit")
    )
    generation_id_counter = collections.Counter(
        row["generation_id"] for row in raw
    )

    task_predictions = [
        row for row in predictions if "reference_check" in row
    ]
    e2e_predictions = [
        row for row in predictions if "end_to_end" in row
    ]
    task_raw = [row for row in raw if row["stage"] == "task_eval"]
    e2e_raw = [row for row in raw if row["stage"] != "task_eval"]

    pred_task = {
        (
            row["condition"],
            row["task"],
            row["example_id"],
            row["split"],
        ): row
        for row in task_predictions
    }
    task_mismatches = []
    for row in task_raw:
        key = (row["condition"], row["task"], row["example_id"], row["split"])
        pred = pred_task.get(key)
        if pred is None or pred["prediction_sha256"] != row["response_sha256"]:
            task_mismatches.append(key)
    extra_task_predictions = set(pred_task) - {
        (row["condition"], row["task"], row["example_id"], row["split"])
        for row in task_raw
    }

    e2e_by_key = {
        (row["condition"], row["end_to_end"]["example_id"], row["end_to_end"]["split"]): row[
            "end_to_end"
        ]
        for row in e2e_predictions
    }
    e2e_mismatches = []
    for row in e2e_raw:
        key = (row["condition"], row["example_id"], row["split"])
        e2e = e2e_by_key.get(key)
        if e2e is None:
            e2e_mismatches.append(key)
            continue
        task = row["stage"].split("_")[-1]
        token_data = e2e["tokens"].get(task)
        if token_data is None:
            e2e_mismatches.append(key)
            continue
        for field in ("input_tokens", "new_tokens", "max_new_tokens", "hit_token_limit"):
            if row[field] != token_data[field]:
                e2e_mismatches.append(key)
                break

    raw_by_condition = collections.Counter(row["condition"] for row in raw)
    prediction_by_condition = collections.Counter(
        row["condition"] for row in predictions
    )
    summary = json.loads((TEST_RUN / "summary.json").read_text(encoding="utf-8"))
    summary_comparison = {}
    for condition in CONDITIONS:
        summary_comparison[condition] = {
            "summary_generation_calls": summary["models"][condition]["generation_calls"],
            "raw_cache_hit_false_rows": cache_hit_false_by_condition[condition],
            "summary_cached_responses_reused": summary["models"][condition]["cached_responses_reused"],
            "raw_cache_hit_true_rows": cache_hit_by_condition[condition],
        }
    summary_comparison["base_few_shot"]["summary_truncated_responses"] = (
        summary["models"]["base_few_shot"]["truncated_responses"]
    )
    summary_comparison["base_few_shot"]["raw_hit_limit_usage_rows"] = sum(
        row["hit_token_limit"] for row in raw if row["condition"] == "base_few_shot"
    )
    summary_comparison["base_few_shot"]["raw_unique_hit_limit_generation_ids"] = len(
        {
            row["generation_id"]
            for row in raw
            if row["condition"] == "base_few_shot"
            and row["hit_token_limit"]
            and not row["cache_hit"]
        }
    )
    return {
        "raw_lines": len(raw),
        "raw_full_line_duplicates": duplicate_full_lines,
        "duplicate_generation_ids": duplicate_generation_ids,
        "duplicate_response_keys": duplicate_response_keys,
        "cache_hit_rows": cache_hits,
        "cache_hit_false_rows": len(raw) - cache_hits,
        "cache_hit_true_by_condition": dict(sorted(cache_hit_by_condition.items())),
        "cache_hit_false_by_condition": dict(
            sorted(cache_hit_false_by_condition.items())
        ),
        "duplicate_generation_ids_by_condition": dict(
            sorted(cache_hit_by_condition.items())
        ),
        "raw_by_condition": dict(sorted(raw_by_condition.items())),
        "predictions_lines": len(predictions),
        "task_prediction_rows": len(task_predictions),
        "end_to_end_prediction_rows": len(e2e_predictions),
        "task_raw_rows": len(task_raw),
        "end_to_end_raw_rows": len(e2e_raw),
        "task_correspondence_mismatches": len(task_mismatches),
        "extra_task_prediction_keys": len(extra_task_predictions),
        "end_to_end_correspondence_mismatches": len(e2e_mismatches),
        "prediction_rows_by_condition": dict(sorted(prediction_by_condition.items())),
        "no_responses_reused": cache_hits == 0,
        "summary_vs_raw": summary_comparison,
    }


def prove_results(
    raw: List[Dict[str, Any]],
    predictions: List[Dict[str, Any]],
    metadata: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    raw_by_key = {
        (row["condition"], row["task"], row["example_id"], row["stage"]): row
        for row in raw
        if row["task"] == "prove" and row["stage"] == "task_eval"
    }
    rows = []
    for pred in predictions:
        if pred.get("task") != "prove":
            continue
        meta = metadata.get(pred["example_id"])
        if meta is None:
            raise ValueError(f"Missing metadata for prove id {pred['example_id']}")
        raw_row = raw_by_key[
            (pred["condition"], pred["task"], pred["example_id"], "task_eval")
        ]
        response = first_json_object(raw_row["response"])
        valid_claim = (
            response.get("valid") if isinstance(response, dict) else None
        )
        valid_claim = valid_claim if type(valid_claim) is bool else None
        gold_valid = meta["kind"] == "valid"
        verdict_correct = (
            valid_claim is not None and valid_claim is gold_valid
        )
        verified = bool(pred["reference_check"].get("verified"))
        countermodel_verified = (
            meta["kind"] == "invalid" and verified
        )
        failure_category = None
        if meta["kind"] == "invalid" and not verified:
            if valid_claim is True:
                failure_category = "said_valid"
            elif valid_claim is False:
                _, failure_category = valid_countermodel(
                    meta,
                    response.get("countermodel") if response else None,
                )
            else:
                failure_category = "no_parseable"
        rows.append(
            {
                "example_id": pred["example_id"],
                "condition": pred["condition"],
                "origin": meta["origin"],
                "gold_valid": gold_valid,
                "structure_key": meta["structure_key"] or pred["example_id"],
                "fallacy_type": meta["fallacy_type"],
                "complexity": meta["complexity"],
                "heldout_fallacy": meta["heldout_fallacy"],
                "verdict_correct": verdict_correct,
                "verified": verified,
                "countermodel_verified": countermodel_verified,
                "failure_category": failure_category,
            }
        )

    groups: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = collections.defaultdict(list)
    for row in rows:
        groups[(row["condition"], row["origin"], "valid" if row["gold_valid"] else "invalid")].append(row)

    output: Dict[str, Any] = {}
    for (condition, origin, gold_class), group in sorted(groups.items()):
        successes = [row["verdict_correct"] for row in group]
        verified = [row["verified"] for row in group]
        clusters = [row["structure_key"] for row in group]
        group_name = f"{condition}|{origin}|{gold_class}"
        output[group_name] = {
            "condition": condition,
            "origin": origin,
            "gold_class": gold_class,
            "n": len(group),
            "verdict_correct": sum(successes),
            "verdict_correct_rate": sum(successes) / len(group),
            "verdict_correct_ci95_clustered": cluster_bootstrap_ci(
                successes,
                clusters,
                group_seed(group_name + "|verdict"),
            ),
            "verified": sum(verified),
            "verified_rate": sum(verified) / len(group),
            "verified_ci95_clustered": cluster_bootstrap_ci(
                verified,
                clusters,
                group_seed(group_name + "|verified"),
            ),
        }
        if gold_class == "invalid":
            output[group_name]["countermodel_verified"] = sum(
                row["countermodel_verified"] for row in group
            )
            output[group_name]["failure_categories"] = dict(
                sorted(
                    collections.Counter(
                        row["failure_category"]
                        for row in group
                        if row["failure_category"] is not None
                    ).items()
                )
            )

    heldout: Dict[str, Any] = {}
    for condition in ADAPTER_CONDITIONS:
        for fallacy in ("antecedent_weakening", "denying_a_conjunct"):
            group = [
                row
                for row in rows
                if row["condition"] == condition
                and row["origin"] == "test_new"
                and row["fallacy_type"] == fallacy
            ]
            verdicts = collections.Counter()
            for row in group:
                raw_row = raw_by_key[
                    (condition, "prove", row["example_id"], "task_eval")
                ]
                response = first_json_object(raw_row["response"])
                claim = response.get("valid") if response else None
                verdicts["valid" if claim is True else "invalid" if claim is False else "no_parseable"] += 1
            heldout[f"{condition}|{fallacy}"] = {
                "n": len(group),
                "verdict_distribution": dict(sorted(verdicts.items())),
                "countermodel_verified": sum(row["verified"] for row in group),
                "complexity": dict(
                    sorted(collections.Counter(row["complexity"] for row in group).items())
                ),
            }

    known = {}
    for condition in ADAPTER_CONDITIONS:
        for complexity in ("complex", "non_complex"):
            group = [
                row
                for row in rows
                if row["condition"] == condition
                and row["origin"] == "test_new"
                and row["gold_valid"] is False
                and row["fallacy_type"] is not None
                and row["heldout_fallacy"] is False
                and ((row["complexity"] == "complex") if complexity == "complex" else row["complexity"] != "complex")
            ]
            known[f"{condition}|{complexity}"] = {
                "n": len(group),
                "verdict_correct": sum(row["verdict_correct"] for row in group),
                "countermodel_verified": sum(row["verified"] for row in group),
                "rate_verified": sum(row["verified"] for row in group) / len(group)
                if group else None,
            }

    return {
        "groups": output,
        "heldout_fallacies": heldout,
        "known_fallacies_by_complexity": known,
    }


def e2e_results(predictions: List[Dict[str, Any]]) -> Dict[str, Any]:
    rows = [
        row["end_to_end"]
        for row in predictions
        if "end_to_end" in row
        and row["end_to_end"].get("split") == "test_fallacy_heldout"
    ]
    categories = collections.defaultdict(collections.Counter)
    for row in rows:
        status = row["stage_status"]
        if row["logical_success"]:
            category = "success"
        elif not status["extract_valid"]:
            category = "extract_invalid"
        elif not status["formalize_valid"]:
            category = "formalize_invalid"
        elif not row["formalize_check"].get("verified"):
            category = "formalize_structure_mismatch"
        elif not status["prove_verified"]:
            category = "prove_not_verified"
        elif not row["verdict_correct"]:
            category = "verdict_incorrect"
        else:
            category = "unexpected"
        categories[row["condition"]][category] += 1

    by_condition = {
        condition: {
            example["example_id"]: (
                "success"
                if example["logical_success"]
                else "extract_invalid"
                if not example["stage_status"]["extract_valid"]
                else "formalize_invalid"
                if not example["stage_status"]["formalize_valid"]
                else "formalize_structure_mismatch"
                if not example["formalize_check"].get("verified")
                else "prove_not_verified"
                if not example["stage_status"]["prove_verified"]
                else "verdict_incorrect"
                if not example["verdict_correct"]
                else "unexpected"
            )
            for example in rows
            if example["condition"] == condition
        }
        for condition in ADAPTER_CONDITIONS
    }
    transitions = collections.Counter(
        (by_condition["adapter_zero_shot"][example_id], by_condition["adapter_few_shot"][example_id])
        for example_id in by_condition["adapter_zero_shot"]
    )
    return {
        "condition_stage_counts": {
            condition: dict(sorted(categories[condition].items()))
            for condition in ADAPTER_CONDITIONS
        },
        "adapter_zero_to_few_transitions": {
            f"{source}->{target}": count
            for (source, target), count in sorted(transitions.items())
        },
        "n": len(rows),
    }


def extract_format(
    raw: List[Dict[str, Any]],
) -> Dict[str, Any]:
    output = {}
    for condition in ("adapter_zero_shot", "adapter_few_shot"):
        for split in ("ergotts_test", "test_gen", "test_fallacy_heldout"):
            rows = [
                row
                for row in raw
                if row["condition"] == condition
                and row["task"] == "extract"
                and row["stage"] == "task_eval"
                and row["split"] == split
            ]
            categories = collections.Counter()
            schema_valid = 0
            for row in rows:
                category, valid_schema = extract_format_category(row["response"])
                categories[category] += 1
                schema_valid += int(valid_schema)
            output[f"{condition}|{split}"] = {
                "n": len(rows),
                "format_categories": dict(sorted(categories.items())),
                "schema_valid": schema_valid,
            }
    return output


def base_truncation(
    raw: List[Dict[str, Any]],
    predictions: List[Dict[str, Any]],
) -> Dict[str, Any]:
    generated_by_id = {
        row["generation_id"]: row
        for row in raw
        if row["condition"] == "base_few_shot"
        and row["hit_token_limit"]
        and not row["cache_hit"]
    }
    truncated = list(generated_by_id.values())
    task_pred = {
        (row["condition"], row["task"], row["example_id"], row["split"]): row
        for row in predictions
        if "reference_check" in row
    }
    e2e_pred = {
        (row["condition"], row["end_to_end"]["example_id"], row["end_to_end"]["split"]): row[
            "end_to_end"
        ]
        for row in predictions
        if "end_to_end" in row
    }
    counts = collections.Counter()
    by_task_stage = collections.defaultdict(collections.Counter)
    first_object_count = 0
    for row in truncated:
        obj = first_json_object(row["response"])
        complete = obj is not None
        first_object_count += int(complete)
        if row["stage"] == "task_eval":
            pred = task_pred[
                (row["condition"], row["task"], row["example_id"], row["split"])
            ]
            passed = bool(pred["reference_check"].get("passed"))
            if pred["reference_check"].get("verified") is not None:
                passed = bool(pred["reference_check"].get("verified"))
        else:
            e2e = e2e_pred[
                (row["condition"], row["example_id"], row["split"])
            ]
            task = row["stage"].split("_")[-1]
            if task == "extract":
                passed = bool(e2e["extract_check"].get("passed"))
            elif task == "formalize":
                passed = bool(e2e["formalize_check"].get("verified"))
            else:
                passed = bool(e2e["prove_check"].get("verified"))
        if complete:
            outcome = "complete_object_reference_passed" if passed else "content_failure"
        else:
            outcome = "truncation_failure"
        counts[outcome] += 1
        by_task_stage[f"{row['task']}|{row['stage']}"][outcome] += 1
    return {
        "truncated_rows": len(truncated),
        "first_complete_json_object": first_object_count,
        "failure_outcomes": dict(sorted(counts.items())),
        "by_task_and_stage": {
            key: dict(sorted(value.items()))
            for key, value in sorted(by_task_stage.items())
        },
    }


def prepare_blind_review() -> Dict[str, Any]:
    output_dir = HERE
    sample = load_jsonl(PROTOCOL / "ergotts_manual_review_sample_seed43.jsonl")
    eval_rows = load_jsonl(PROCESSED / "eval_extract.jsonl")
    source_rows = {
        example_hash(row["id"]): row
        for row in eval_rows
        if row.get("split") == "ergotts_test"
    }
    raw = load_jsonl(TEST_RUN / "raw_responses.jsonl")
    raw_by_id: Dict[str, Dict[str, str]] = collections.defaultdict(dict)
    for row in raw:
        if (
            row.get("task") == "extract"
            and row.get("stage") == "task_eval"
            and row.get("example_id") in source_rows
            and row.get("condition") in REVIEW_CONDITIONS
        ):
            previous = raw_by_id[row["example_id"]].get(row["condition"])
            if previous is not None and previous != row["response"]:
                raise ValueError("Conflicting raw responses.")
            raw_by_id[row["example_id"]][row["condition"]] = row["response"]
    missing = [
        item["example_id_sha256"]
        for item in sample
        if set(raw_by_id[item["example_id_sha256"]]) != set(REVIEW_CONDITIONS)
    ]
    if missing:
        raise ValueError(f"Missing review responses: {missing}")

    blind_rows = []
    key_rows = []
    for item in sample:
        example_id = item["example_id_sha256"]
        labels = ["A", "B", "C"]
        random.Random(REVIEW_SEED + int(example_id[:8], 16)).shuffle(labels)
        assignment = dict(zip(labels, REVIEW_CONDITIONS))
        responses = raw_by_id[example_id]
        blind_rows.append(
            {
                "review_id": item["review_id"],
                "source_text": source_rows[example_id]["messages"][0]["content"],
                "responses": {
                    label: responses[condition]
                    for label, condition in assignment.items()
                },
                "review_fields": {"best_response": "", "comments": ""},
            }
        )
        key_rows.append(
            {
                "review_id": item["review_id"],
                "example_id_sha256": example_id,
                "condition_by_label": assignment,
            }
        )
    blind_path = output_dir / "ergotts_manual_review_blind_seed43.jsonl"
    key_path = output_dir / "ergotts_manual_review_key_seed43.json"
    if blind_path.exists() or key_path.exists():
        if not (blind_path.exists() and key_path.exists()):
            raise FileExistsError(
                "Only one blind-review output exists; refusing to overwrite."
            )
        return {
            "blind_sheet": str(blind_path),
            "answer_key": str(key_path),
            "review_rows": len(sample),
            "labels": ["A", "B", "C"],
            "condition_names_hidden_in_blind_sheet": True,
            "answer_key_opened": False,
            "outputs_already_existed": True,
        }
    blind_path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in blind_rows),
        encoding="utf-8",
        newline="\n",
    )
    key_path.write_text(
        json.dumps(key_rows, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return {
        "blind_sheet": str(blind_path),
        "answer_key": str(key_path),
        "review_rows": len(blind_rows),
        "labels": ["A", "B", "C"],
        "condition_names_hidden_in_blind_sheet": True,
        "answer_key_opened": False,
    }


def main() -> None:
    HERE.mkdir(parents=True, exist_ok=True)
    raw, predictions = load_run()
    metadata, _ = build_metadata()
    integrity_result = integrity(raw, predictions)
    prove_result = prove_results(raw, predictions, metadata)
    e2e_result = e2e_results(predictions)
    extract_result = extract_format(raw)
    truncation_result = base_truncation(raw, predictions)
    blind_result = prepare_blind_review()
    report = {
        "label": "exploratorio, posterior al test",
        "integrity": integrity_result,
        "prove": prove_result,
        "heldout_e2e": e2e_result,
        "adapter_few_shot_extract_format": extract_result,
        "base_few_shot_truncation": truncation_result,
        "blind_review": blind_result,
    }
    write_json(HERE / "test_analysis.json", report)

    lines = [
        "# Análisis exploratorio, posterior al test",
        "",
        "## Integridad",
        f"- Líneas raw: {integrity_result['raw_lines']}",
        f"- Duplicados exactos: {integrity_result['raw_full_line_duplicates']}",
        f"- Cache hits: {integrity_result['cache_hit_rows']}",
        f"- Correspondencia task: {integrity_result['task_correspondence_mismatches']} errores",
        f"- Correspondencia E2E: {integrity_result['end_to_end_correspondence_mismatches']} errores",
        "",
        "## prove",
    ]
    for key, item in sorted(prove_result["groups"].items()):
        lines.append(
            f"- {key}: n={item['n']}, veredicto={item['verdict_correct']}/{item['n']}, "
            f"verificado={item['verified']}/{item['n']}"
        )
    lines.extend(["", "## heldout E2E"])
    lines.append(json.dumps(e2e_result, ensure_ascii=False, sort_keys=True))
    lines.extend(["", "## extract format"])
    lines.append(json.dumps(extract_result, ensure_ascii=False, sort_keys=True))
    lines.extend(["", "## truncación base"])
    lines.append(json.dumps(truncation_result, ensure_ascii=False, sort_keys=True))
    lines.extend(["", "## hoja ciega"])
    lines.append(json.dumps(blind_result, ensure_ascii=False, sort_keys=True))
    write_markdown(HERE / "test_analysis.md", "\n".join(lines) + "\n")


if __name__ == "__main__":
    main()

"""Strict integrity and leakage audit for modular training datasets."""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Set, Tuple

import cnl
import data_pipeline as dp
import logic_verifier as lv


TASKS = ("extract", "formalize", "prove")
TRAIN_FILES = {task: f"sft_{task}.jsonl" for task in TASKS}
EVAL_FILES = {task: f"eval_{task}.jsonl" for task in TASKS}
ALLOWED_EVAL_SPLITS = {
    "val",
    "test_gen",
    "test_fallacy_heldout",
    "ergotts_test",
}
DOMAIN_HOLDOUTS = {"chemistry", "law"}


class Audit:
    def __init__(self) -> None:
        self.errors: List[str] = []
        self.notes: List[str] = []

    def require(self, condition: bool, message: str) -> None:
        if not condition:
            self.errors.append(message)


def _read_jsonl(path: Path, audit: Audit) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                try:
                    value = json.loads(line)
                except json.JSONDecodeError as exc:
                    audit.errors.append(
                        f"{path.name}:{line_number}: invalid JSON ({exc})."
                    )
                    continue
                if not isinstance(value, dict):
                    audit.errors.append(
                        f"{path.name}:{line_number}: each row must be an object."
                    )
                    continue
                rows.append(value)
    except OSError as exc:
        audit.errors.append(f"Cannot read {path.name}: {exc}")
    return rows


def _json_target(row: Dict[str, Any]) -> Dict[str, Any]:
    messages = row.get("messages")
    if not isinstance(messages, list):
        raise ValueError("messages must be a list.")
    users = [item for item in messages if item.get("role") == "user"]
    assistants = [item for item in messages if item.get("role") == "assistant"]
    if len(users) != 1 or len(assistants) != 1:
        raise ValueError("expected exactly one user and one assistant message.")
    target = json.loads(assistants[0]["content"])
    if not isinstance(target, dict):
        raise ValueError("assistant target must be a JSON object.")
    return target


def _prompt_text(row: Dict[str, Any]) -> str:
    return next(
        item["content"] for item in row["messages"]
        if item.get("role") == "user"
    )


def _proof_input(prompt: str) -> Tuple[List[Tuple], Tuple]:
    match = re.search(
        r"PREMISES:\s*\n(.*?)\nCONCLUSION:\s*\n(.*)\s*$",
        prompt,
        flags=re.DOTALL,
    )
    if match is None:
        raise ValueError("prove prompt has no PREMISES/CONCLUSION sections.")
    premises: List[Tuple] = []
    for line in match.group(1).splitlines():
        item = re.match(r"\s*\d+\.\s*(.+?)\s*$", line)
        if item is None:
            raise ValueError(f"unrecognized proof premise line: {line!r}")
        premises.append(lv.parse_formula(item.group(1)))
    if not premises:
        raise ValueError("prove prompt contains no premises.")
    conclusion = lv.parse_formula(match.group(2).strip())
    return premises, conclusion


def _formalize_input(prompt: str) -> Tuple[Dict[str, str], List[str], str]:
    match = re.search(
        r"SYMBOLS:\s*\n(.*?)\nPREMISES:\s*\n(.*?)\nCONCLUSION:\s*\n(.*)\s*$",
        prompt,
        flags=re.DOTALL,
    )
    if match is None:
        raise ValueError("formalize prompt has malformed SYMBOLS/PREMISES sections.")
    symbols: Dict[str, str] = {}
    for line in match.group(1).splitlines():
        item = re.match(r"\s*([a-z])\s*:\s*(.+?)\s*$", line)
        if item is None:
            raise ValueError(f"unrecognized symbol line: {line!r}")
        symbols[item.group(1)] = item.group(2)
    premises: List[str] = []
    for line in match.group(2).splitlines():
        item = re.match(r"\s*\d+\.\s*(.+?)\s*$", line)
        if item is None:
            raise ValueError(f"unrecognized formalization premise line: {line!r}")
        premises.append(item.group(1))
    if not premises or not symbols:
        raise ValueError("formalize prompt must contain symbols and premises.")
    return symbols, premises, match.group(3).strip()


def _audit_task_rows(
    task: str,
    rows: List[Dict[str, Any]],
    expected_split: str,
    records: Dict[str, Dict[str, Any]],
    audit: Audit,
) -> None:
    seen_ids: Set[str] = set()
    seen_prompts: Dict[str, str] = {}
    for index, row in enumerate(rows):
        row_id = row.get("id")
        if not isinstance(row_id, str) or not row_id:
            audit.errors.append(f"{task}/{expected_split}[{index}]: missing string id.")
            continue
        if row_id in seen_ids:
            audit.errors.append(
                f"{task}/{expected_split}: duplicate row id {row_id}."
            )
        seen_ids.add(row_id)
        if row.get("task") != task:
            audit.errors.append(
                f"{task}/{expected_split}/{row_id}: wrong task {row.get('task')!r}."
            )
        if (
            expected_split != "evaluation"
            and row.get("split") != expected_split
        ):
            audit.errors.append(
                f"{task}/{expected_split}/{row_id}: wrong split {row.get('split')!r}."
            )
        record = records.get(row_id)
        if record is None:
            audit.errors.append(
                f"{task}/{expected_split}/{row_id}: id missing from records.jsonl."
            )
        try:
            prompt = _prompt_text(row)
            target = _json_target(row)
        except (ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
            audit.errors.append(
                f"{task}/{expected_split}/{row_id}: malformed messages/target ({exc})."
            )
            continue
        previous_target = seen_prompts.get(prompt)
        if previous_target is not None:
            audit.errors.append(
                f"{task}/{expected_split}/{row_id}: duplicate prompt in task export."
            )
        else:
            seen_prompts[prompt] = json.dumps(target, sort_keys=True, ensure_ascii=False)

        if task == "extract":
            if record is None:
                continue
            expected_symbols = sorted(
                record.get("symbols", {}).values(),
                key=lambda value: (value.casefold(), value),
            )
            expected_keys = [chr(ord("a") + i) for i in range(len(expected_symbols))]
            expected_conclusion = record.get("conclusion_nl", "")
            if expected_conclusion:
                expected_conclusion = (
                    expected_conclusion[0].upper() + expected_conclusion[1:]
                )
            audit.require(
                target.get("symbols")
                == dict(zip(expected_keys, expected_symbols)),
                f"{task}/{row_id}: target symbols differ from canonical record labels.",
            )
            audit.require(
                target.get("premises") == record.get("premises_nl"),
                f"{task}/{row_id}: target premises differ from source annotation.",
            )
            audit.require(
                target.get("conclusion") == expected_conclusion,
                f"{task}/{row_id}: target conclusion differs from normalized annotation.",
            )

        elif task == "formalize":
            if record is None:
                continue
            if (
                record.get("source") == "ergotts"
                and record.get("raw_source_idx")
                in dp.FORMALIZE_ANNOTATION_EXCLUSIONS
            ):
                audit.errors.append(
                    f"{task}/{row_id}: excluded Ergotts annotation leaked into export."
                )
            try:
                target_premises = target["premises"]
                target_conclusion = target["conclusion"]
                if not isinstance(target_premises, list) or not target_premises:
                    raise ValueError("target premises must be a non-empty list.")
                target_asts = [lv.parse_formula(item) for item in target_premises]
                target_conclusion_ast = lv.parse_formula(target_conclusion)
                record_asts = [
                    lv.parse_formula(item)
                    for item in record["premises_formal"]
                ]
                record_conclusion_ast = lv.parse_formula(
                    record["conclusion_formal"]
                )
                audit.require(
                    target_asts == record_asts
                    and target_conclusion_ast == record_conclusion_ast,
                    f"{task}/{row_id}: target formulas differ from source record.",
                )
                if record.get("source") == "generated":
                    symbols, nl_premises, nl_conclusion = _formalize_input(prompt)
                    audit.require(
                        [
                            cnl.parse_cnl(item, symbols)
                            for item in nl_premises
                        ] == target_asts,
                        f"{task}/{row_id}: generated NL premise does not match gold formula.",
                    )
                    audit.require(
                        cnl.parse_cnl(nl_conclusion, symbols)
                        == target_conclusion_ast,
                        f"{task}/{row_id}: generated NL conclusion does not match gold formula.",
                    )
            except (KeyError, TypeError, ValueError, lv.FormulaError, cnl.CNLError) as exc:
                audit.errors.append(f"{task}/{row_id}: invalid formalization ({exc}).")

        elif task == "prove":
            try:
                premises, conclusion = _proof_input(prompt)
                label = target.get("valid")
                if not isinstance(label, bool):
                    raise ValueError("valid label must be boolean.")
                semantically_valid, countermodel = lv.entails(premises, conclusion)
                audit.require(
                    semantically_valid == label,
                    f"{task}/{row_id}: validity label contradicts semantic entailment.",
                )
                if record is not None:
                    audit.require(
                        (record.get("kind") == "valid") == label,
                        f"{task}/{row_id}: validity label differs from record kind.",
                    )
                    audit.require(
                        [lv.parse_formula(item) for item in record["premises_formal"]]
                        == premises
                        and lv.parse_formula(record["conclusion_formal"]) == conclusion,
                        f"{task}/{row_id}: proof prompt differs from source record formulas.",
                    )
                if label:
                    proof = target.get("proof")
                    if not isinstance(proof, str) or not proof.strip():
                        raise ValueError("valid proof target is empty.")
                    report = lv.verify_proof(proof)
                    audit.require(
                        report.ok and report.argument_valid is True,
                        f"{task}/{row_id}: proof fails verification ({sorted(report.error_codes())}).",
                    )
                    cited_premises = Counter(
                        lv.parse_formula(item) for item in report.premises
                    )
                    prompt_premises = Counter(premises)
                    audit.require(
                        not (cited_premises - prompt_premises),
                        f"{task}/{row_id}: proof cites a premise absent from the prompt.",
                    )
                    audit.require(
                        report.conclusion is not None
                        and lv.parse_formula(report.conclusion) == conclusion,
                        f"{task}/{row_id}: proof conclusion differs from prompt.",
                    )
                else:
                    model = target.get("countermodel")
                    variables = set().union(
                        *(lv.variables(item) for item in [*premises, conclusion])
                    )
                    if not isinstance(model, dict):
                        raise ValueError("invalid proof target lacks countermodel.")
                    audit.require(
                        variables == set(model)
                        and all(type(model.get(variable)) is bool for variable in variables),
                        f"{task}/{row_id}: countermodel must assign exactly all prompt variables.",
                    )
                    audit.require(
                        all(lv.evaluate(item, model) for item in premises)
                        and not lv.evaluate(conclusion, model),
                        f"{task}/{row_id}: countermodel does not falsify this argument.",
                    )
                    if record is not None:
                        audit.require(
                            target.get("fallacy_type") == record.get("fallacy_type"),
                            f"{task}/{row_id}: fallacy label differs from source record.",
                        )
            except (KeyError, TypeError, ValueError, lv.FormulaError) as exc:
                audit.errors.append(f"{task}/{row_id}: invalid proof example ({exc}).")


def run_audit(root: Path) -> Tuple[Audit, Dict[str, Any]]:
    audit = Audit()
    loaded: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for task in TASKS:
        for split, paths in (
            ("train", TRAIN_FILES),
            ("evaluation", EVAL_FILES),
        ):
            path = root / paths[task]
            loaded[(task, split)] = _read_jsonl(path, audit)
    consolidated_train = _read_jsonl(root / "sft_modular_train.jsonl", audit)
    consolidated_val = _read_jsonl(root / "sft_modular_val.jsonl", audit)

    records_rows = _read_jsonl(root / "records.jsonl", audit)
    records: Dict[str, Dict[str, Any]] = {}
    for index, record in enumerate(records_rows):
        record_id = record.get("id")
        if not isinstance(record_id, str) or not record_id:
            audit.errors.append(f"records.jsonl[{index}]: missing string id.")
            continue
        if record_id in records:
            audit.errors.append(f"records.jsonl: duplicate record id {record_id}.")
        records[record_id] = record

    train_rows: Dict[str, List[Dict[str, Any]]] = {}
    eval_rows: Dict[str, List[Dict[str, Any]]] = {}
    for task in TASKS:
        train_rows[task] = loaded[(task, "train")]
        eval_rows[task] = loaded[(task, "evaluation")]
        _audit_task_rows(task, train_rows[task], "train", records, audit)
        _audit_task_rows(
            task,
            eval_rows[task],
            "evaluation",
            records,
            audit,
        )
        for row in eval_rows[task]:
            if row.get("split") not in ALLOWED_EVAL_SPLITS:
                audit.errors.append(
                    f"{task}/{row.get('id')}: unsupported evaluation split {row.get('split')!r}."
                )
        for row in train_rows[task]:
            if row.get("split") != "train":
                audit.errors.append(
                    f"{task}/{row.get('id')}: non-train row in SFT file."
                )

    for label, rows, expected_split, source_rows in (
        (
            "sft_modular_train.jsonl",
            consolidated_train,
            "train",
            [row for task in TASKS for row in train_rows[task]],
        ),
        (
            "sft_modular_val.jsonl",
            consolidated_val,
            "val",
            [
                row for task in TASKS for row in eval_rows[task]
                if row.get("split") == "val"
            ],
        ),
    ):
        expected_by_task_id = {
            (row.get("task"), row.get("id")): row for row in source_rows
        }
        actual_by_task_id: Dict[Tuple[Any, Any], Dict[str, Any]] = {}
        for index, row in enumerate(rows):
            task_id = (row.get("task"), row.get("id"))
            if task_id in actual_by_task_id:
                audit.errors.append(
                    f"{label}[{index}]: duplicate task/ID pair {task_id}."
                )
            actual_by_task_id[task_id] = row
            if row.get("split") != expected_split:
                audit.errors.append(
                    f"{label}/{row.get('id')}: expected split {expected_split!r}."
                )
        audit.require(
            actual_by_task_id == expected_by_task_id,
            f"{label} rows differ from their source task files or contain extra data.",
        )

    train_ids_by_task: Dict[str, Set[str]] = {}
    eval_ids_by_task: Dict[str, Set[str]] = {}
    train_prompts_by_task: Dict[str, Set[str]] = {}
    eval_prompts_by_task: Dict[str, Set[str]] = {}
    for task in TASKS:
        train_ids_by_task[task] = {row.get("id") for row in train_rows[task]}
        eval_ids_by_task[task] = {row.get("id") for row in eval_rows[task]}
        train_prompts_by_task[task] = {
            _prompt_text(row) for row in train_rows[task]
            if isinstance(row.get("messages"), list)
        }
        eval_prompts_by_task[task] = {
            _prompt_text(row) for row in eval_rows[task]
            if isinstance(row.get("messages"), list)
        }
        audit.require(
            not train_ids_by_task[task] & eval_ids_by_task[task],
            f"{task}: record IDs overlap train and evaluation.",
        )
        audit.require(
            not train_prompts_by_task[task] & eval_prompts_by_task[task],
            f"{task}: exact prompts overlap train and evaluation.",
        )

    split_map_by_task = {}
    intentional_structure_overlaps: Dict[str, int] = {}
    for task in TASKS:
        train_records = [
            records[row["id"]] for row in train_rows[task]
            if row.get("id") in records
        ]
        evaluation_records = [
            records[row["id"]] for row in eval_rows[task]
            if row.get("id") in records
        ]
        train_structures: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        eval_structures: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for record in train_records:
            if record.get("structure_key"):
                train_structures[record["structure_key"]].append(record)
        for record in evaluation_records:
            if record.get("structure_key"):
                eval_structures[record["structure_key"]].append(record)
        overlap = set(train_structures) & set(eval_structures)
        allowed_overlap_count = 0
        for key in overlap:
            eval_group = eval_structures[key]
            train_group = train_structures[key]
            intentional_domain_holdout = (
                task in ("extract", "formalize")
                and all(
                    row.get("split") == "test_gen"
                    and row.get("source") == "generated"
                    and row.get("kind") == "invalid"
                    and row.get("domain") in DOMAIN_HOLDOUTS
                    for row in eval_group
                )
                and all(row.get("domain") not in DOMAIN_HOLDOUTS for row in train_group)
            )
            if intentional_domain_holdout:
                allowed_overlap_count += 1
            else:
                audit.errors.append(
                    f"{task}: unintended structure leakage for group {key}."
                )
        intentional_structure_overlaps[task] = allowed_overlap_count

        if task == "prove":
            audit.require(
                not overlap,
                "prove: no canonical argument structure may cross train/evaluation.",
            )
        split_map_by_task[task] = {
            "train_ids": train_ids_by_task[task],
            "eval_ids": eval_ids_by_task[task],
        }

    for record in records.values():
        if record.get("source") == "ergotts":
            if record.get("split") not in ALLOWED_EVAL_SPLITS | {"train"}:
                audit.errors.append(
                    f"Ergotts record {record['id']} has unknown split {record.get('split')!r}."
                )
    ergotts_group_splits: Dict[str, Set[str]] = defaultdict(set)
    for record in records.values():
        if record.get("source") == "ergotts" and record.get("structure_key"):
            ergotts_group_splits[record["structure_key"]].add(record.get("split"))
    crossing_ergotts_groups = sum(
        len(splits) > 1 for splits in ergotts_group_splits.values()
    )
    audit.require(
        crossing_ergotts_groups == 0,
        f"{crossing_ergotts_groups} Ergotts structures cross source splits.",
    )

    manifest_path = root / "modular_data_splits.json"
    data_splits_path = root / "data_splits.json"
    try:
        with manifest_path.open("r", encoding="utf-8") as stream:
            manifest = json.load(stream)
        with data_splits_path.open("r", encoding="utf-8") as stream:
            data_splits = json.load(stream)
    except (OSError, json.JSONDecodeError) as exc:
        audit.errors.append(f"Cannot load split manifests: {exc}")
        manifest = {}
        data_splits = {}

    audit.require(
        data_splits.get("modular") == manifest,
        "data_splits.json modular manifest differs from modular_data_splits.json.",
    )
    expected_train_manifest = {
        task: [row.get("id") for row in train_rows[task]]
        for task in TASKS
    }
    expected_eval_manifest = {
        task: {
            split: [
                row.get("id") for row in eval_rows[task]
                if row.get("split") == split
            ]
            for split in sorted({row.get("split") for row in eval_rows[task]})
        }
        for task in TASKS
    }
    audit.require(
        manifest.get("train") == expected_train_manifest,
        "modular_data_splits.json train IDs do not match exported SFT files.",
    )
    audit.require(
        manifest.get("evaluation") == expected_eval_manifest,
        "modular_data_splits.json evaluation IDs do not match eval JSONL files.",
    )
    record_split_ids: Dict[str, List[str]] = defaultdict(list)
    for record in records.values():
        record_split_ids[record.get("split", "missing")].append(record["id"])
    expected_record_splits = {
        split: sorted(ids) for split, ids in record_split_ids.items()
    }
    actual_record_splits = {
        split: sorted(ids)
        for split, ids in data_splits.get("splits", {}).items()
    }
    audit.require(
        actual_record_splits == expected_record_splits,
        "data_splits.json record split IDs do not match records.jsonl.",
    )

    train_prove_targets = [
        _json_target(row) for row in train_rows["prove"]
    ]
    prove_train_labels = Counter(
        target.get("valid") for target in train_prove_targets
    )
    val_prove_targets = [
        _json_target(row)
        for row in eval_rows["prove"]
        if row.get("split") == "val"
    ]
    prove_val_labels = Counter(target.get("valid") for target in val_prove_targets)
    audit.require(
        prove_train_labels[True] == prove_train_labels[False] > 0,
        f"prove training is not class balanced: {dict(prove_train_labels)}.",
    )
    audit.require(
        prove_val_labels[True] == prove_val_labels[False] > 0,
        f"prove validation is not class balanced: {dict(prove_val_labels)}.",
    )
    curated_schemas = Counter(
        records[row["id"]].get("schema_id")
        for row in train_rows["prove"]
        if row.get("id") in records
    )
    for schema_id in (33, 34, 35, 36, 37):
        audit.require(
            curated_schemas[schema_id] >= 1,
            f"prove training is missing curated rule schema {schema_id}.",
        )

    audit.notes.append(
        "Intentional extract/formalize domain-transfer structure overlap: "
        + json.dumps(intentional_structure_overlaps, sort_keys=True)
    )
    summary = {
        "records": len(records),
        "train": {task: len(train_rows[task]) for task in TASKS},
        "consolidated_train": len(consolidated_train),
        "consolidated_validation": len(consolidated_val),
        "evaluation": {
            task: dict(Counter(row.get("split") for row in eval_rows[task]))
            for task in TASKS
        },
        "prove_train_labels": dict(prove_train_labels),
        "prove_validation_labels": dict(prove_val_labels),
        "intentional_domain_holdout_structure_overlaps": intentional_structure_overlaps,
        "duplicate_ids_by_task": {
            task: 0 for task in TASKS
        },
        "crossing_ergotts_structure_groups": crossing_ergotts_groups,
    }
    return audit, summary


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("data/processed"),
        help="Dataset workspace directory (default: data/processed).",
    )
    args = parser.parse_args(argv)
    audit, summary = run_audit(args.root.resolve())
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    for note in audit.notes:
        print(f"NOTE: {note}")
    if audit.errors:
        for error in audit.errors:
            print(f"ERROR: {error}", file=sys.stderr)
        print(f"STRICT AUDIT FAILED: {len(audit.errors)} error(s).", file=sys.stderr)
        return 1
    print("STRICT AUDIT PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

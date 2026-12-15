"""Generate and verify a balanced, structure-held-out prove test."""

from __future__ import annotations

import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Set, Tuple

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import data_pipeline as dp
import generators
import logic_verifier as lv


PROCESSED = ROOT / "data" / "processed"
OUTPUT = Path(__file__).resolve().parent
SEED = 43
PER_CLASS = 200
TEST_NAME = "test_prove_seed43"
EXPORTED_FILES = (
    "sft_modular_train.jsonl",
    "sft_modular_val.jsonl",
    "sft_extract.jsonl",
    "sft_formalize.jsonl",
    "sft_prove.jsonl",
    "eval_extract.jsonl",
    "eval_formalize.jsonl",
    "eval_prove.jsonl",
    "eval_end2end.jsonl",
)


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_new_or_identical(path: Path, content: str) -> None:
    if path.exists():
        if path.read_text(encoding="utf-8") != content:
            raise FileExistsError(
                f"Refusing to overwrite an existing, different artifact: {path}"
            )
        return
    path.write_text(content, encoding="utf-8", newline="\n")


def record_key(row: Dict[str, Any]) -> str:
    key = row.get("structure_key")
    if key:
        return key
    return dp.argument_group_key(
        row["premises_formal"], row["conclusion_formal"]
    )


def all_existing_keys(
    records: List[Dict[str, Any]],
) -> Tuple[
    Set[str],
    Set[str],
    Set[str],
    Dict[str, Dict[str, Any]],
]:
    records_by_id = {row["id"]: row for row in records}
    keys: Set[str] = set()
    train_val: Set[str] = set()
    existing_test: Set[str] = set()
    for row in records:
        key = record_key(row)
        keys.add(key)
        if row.get("split") in {"train", "val"}:
            train_val.add(key)
        if row.get("split") not in {"train", "val", None, ""}:
            existing_test.add(key)

    missing_ids = []
    for name in EXPORTED_FILES:
        path = PROCESSED / name
        if not path.is_file():
            raise FileNotFoundError(f"Required source data is missing: {path}")
        for example in load_jsonl(path):
            row = records_by_id.get(example.get("id"))
            if row is None:
                missing_ids.append((name, example.get("id")))
                continue
            key = record_key(row)
            keys.add(key)
            if example.get("split") in {"train", "val"}:
                train_val.add(key)
            if example.get("split") not in {"train", "val", None, ""}:
                existing_test.add(key)
    if missing_ids:
        raise ValueError(
            "Some exported examples have no source record for structure checks: "
            f"{missing_ids[:5]}"
        )
    return keys, train_val, existing_test, records_by_id


def formula_nodes(node: Tuple[Any, ...]) -> int:
    if node[0] in {"var", "bot"}:
        return 1
    return 1 + sum(
        formula_nodes(child)
        for child in node[1:]
        if isinstance(child, tuple)
    )


def complexity(premises: List[str], conclusion: str) -> Dict[str, Any]:
    nodes = [
        lv.parse_formula(formula)
        for formula in [*premises, conclusion]
    ]
    n_variables = len(set().union(*(set(lv.variables(node)) for node in nodes)))
    total_nodes = sum(formula_nodes(node) for node in nodes)
    if n_variables <= 3 and total_nodes <= 8:
        bucket = "simple"
    elif n_variables <= 5 and total_nodes <= 15:
        bucket = "medium"
    else:
        bucket = "complex"
    return {
        "bucket": bucket,
        "variables": n_variables,
        "premises": len(premises),
        "formula_nodes": total_nodes,
    }


def base_variables(record: Dict[str, Any]) -> List[str]:
    variables: Set[str] = set()
    formulas = [*record["premises_formal"], record["conclusion_formal"]]
    for formula in formulas:
        variables.update(lv.variables(lv.parse_formula(formula)))
    proof_text = record.get("proof") or record.get("claimed_proof")
    report = lv.verify_proof(proof_text) if proof_text else None
    if report:
        for line in report.lines:
            if line.formula is not None:
                variables.update(lv.variables(line.formula))
    return sorted(variables)


def candidate_key(
    record: Dict[str, Any], variables: List[str], variant_index: int
) -> Tuple[str, List[str], str]:
    mapping = dp._formula_substitution(variables, variant_index)
    premises = [
        lv.fmt(dp._substitute_ast(lv.parse_formula(formula), mapping))
        for formula in record["premises_formal"]
    ]
    conclusion = lv.fmt(
        dp._substitute_ast(
            lv.parse_formula(record["conclusion_formal"]), mapping
        )
    )
    key = dp.argument_group_key(premises, conclusion)
    return key, premises, conclusion


def base_records() -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    rng = random.Random(SEED)
    valid = []
    for schema_id in sorted(generators.VALID_SCHEMA_CATALOG):
        spec = generators.generate_valid_proof(
            rng, {"schema_ids": [schema_id]}
        )
        valid.append(
            {
                "id": f"valid-schema-{schema_id}",
                "kind": "valid",
                "schema_id": schema_id,
                "fallacy_type": None,
                "premises_formal": [lv.fmt(item) for item in spec.premises],
                "conclusion_formal": lv.fmt(spec.conclusion),
                "proof": spec.proof,
                "claimed_proof": None,
            }
        )

    invalid = []
    for fallacy_type in sorted(generators.FALLACY_CATALOG):
        spec = generators.generate_invalid_from_schema(rng, fallacy_type)
        invalid.append(
            {
                "id": f"invalid-fallacy-{fallacy_type}",
                "kind": "invalid",
                "schema_id": None,
                "fallacy_type": fallacy_type,
                "premises_formal": spec["premises_formal"],
                "conclusion_formal": spec["conclusion_formal"],
                "proof": None,
                "claimed_proof": spec["claimed_proof"],
            }
        )
    return valid, invalid


def enumerate_candidates(
    bases: Iterable[Dict[str, Any]], excluded: Set[str]
) -> Dict[str, List[Dict[str, Any]]]:
    candidates: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    seen: Set[str] = set()
    for base in bases:
        variables = base_variables(base)
        if not variables or 3 * len(variables) > min(
            26 - len(variables), lv.MAX_VARS
        ):
            continue
        for variant_index in range(1, 6 ** len(variables)):
            try:
                key, premises, conclusion = candidate_key(
                    base, variables, variant_index
                )
            except ValueError:
                continue
            if key in excluded or key in seen:
                continue
            seen.add(key)
            group = (
                f"schema_{base['schema_id']}"
                if base["kind"] == "valid"
                else str(base["fallacy_type"])
            )
            candidates[group].append(
                {
                    "base": base,
                    "variant_index": variant_index,
                    "structure_key": key,
                    "premises_formal": premises,
                    "conclusion_formal": conclusion,
                }
            )
    return candidates


def stratified_sample(
    pools: Dict[str, List[Dict[str, Any]]],
    count: int,
    rng: random.Random,
) -> List[Dict[str, Any]]:
    group_names = sorted(pools)
    for group in group_names:
        rng.shuffle(pools[group])
    rng.shuffle(group_names)
    selected = []
    positions = {group: 0 for group in group_names}
    while len(selected) < count:
        progressed = False
        for group in group_names:
            position = positions[group]
            if position < len(pools[group]):
                selected.append(pools[group][position])
                positions[group] += 1
                progressed = True
                if len(selected) == count:
                    break
        if not progressed:
            raise ValueError(
                f"Only {len(selected)} distinct examples available; "
                f"{count} requested."
            )
    return selected


def verify_and_export(
    selected: List[Dict[str, Any]],
    split: str,
    heldout_fallacies: Set[str],
) -> List[Dict[str, Any]]:
    rng = random.Random(SEED)
    output = []
    for candidate in selected:
        base = candidate["base"]
        row = dp._make_proof_variant(
            base,
            candidate["variant_index"],
            "formal",
            SEED,
            rng,
        )
        if row["structure_key"] != candidate["structure_key"]:
            raise AssertionError("Candidate structure changed while materializing.")
        row["split"] = TEST_NAME
        row["task_scope"] = "prove"
        row["heldout_fallacy"] = bool(
            row.get("fallacy_type") in heldout_fallacies
        )
        row["complexity"] = complexity(
            row["premises_formal"], row["conclusion_formal"]
        )

        premise_nodes = [
            lv.parse_formula(item) for item in row["premises_formal"]
        ]
        conclusion_node = lv.parse_formula(row["conclusion_formal"])
        if row["kind"] == "valid":
            report = lv.verify_proof(row["proof"])
            if (
                not report.ok
                or not report.sound
                or not report.rules_ok
                or report.argument_valid is not True
            ):
                raise AssertionError(
                    f"Generated valid label failed proof verification: {row['id']}"
                )
        else:
            valid, countermodel = lv.entails(premise_nodes, conclusion_node)
            if valid or countermodel is None:
                raise AssertionError(
                    f"Generated invalid label is not refuted: {row['id']}"
                )
            if not all(lv.evaluate(node, countermodel) for node in premise_nodes):
                raise AssertionError(
                    f"Countermodel fails a premise: {row['id']}"
                )
            if lv.evaluate(conclusion_node, countermodel):
                raise AssertionError(
                    f"Countermodel does not falsify conclusion: {row['id']}"
                )
            row["countermodel"] = countermodel

        example = dp._prove_example(row, split)
        example.update(
            {
                "source": "generated_proof_seed43",
                "kind": row["kind"],
                "schema_id": row.get("schema_id"),
                "fallacy_type": row.get("fallacy_type"),
                "heldout_fallacy": row["heldout_fallacy"],
                "complexity": row["complexity"],
                "structure_key": row["structure_key"],
            }
        )
        target = json.loads(example["messages"][1]["content"])
        if target["valid"] is not (row["kind"] == "valid"):
            raise AssertionError(f"Exported label mismatch: {row['id']}")
        output.append(example)
    return output


def select_few_shot_ids(
    records_by_id: Dict[str, Dict[str, Any]],
    excluded_keys: Set[str],
) -> Dict[str, List[str]]:
    train_rows = load_jsonl(PROCESSED / "sft_modular_train.jsonl")
    candidates: Dict[Tuple[str, str], List[str]] = defaultdict(list)
    for example in train_rows:
        source = records_by_id.get(example.get("id"))
        if source is None or record_key(source) in excluded_keys:
            continue
        candidates[(example["task"], source["kind"])].append(example["id"])
    rng = random.Random(SEED)
    selected = {}
    for task in ("extract", "formalize", "prove"):
        ids = []
        kinds = ("valid", "invalid") if task == "prove" else ("valid", "valid")
        for kind in dict.fromkeys(kinds):
            choices = sorted(set(candidates[(task, kind)]))
            requested = kinds.count(kind)
            if len(choices) < requested:
                raise ValueError(
                    f"Insufficient non-overlapping few-shot train rows for {task}/{kind}."
                )
            ids.extend(rng.sample(choices, requested))
        selected[task] = ids
    return selected


def main() -> None:
    records = load_jsonl(PROCESSED / "records.jsonl")
    (
        excluded,
        train_val_keys,
        existing_test_keys,
        records_by_id,
    ) = all_existing_keys(records)
    fewshot_excluded_keys = {
        record_key(row)
        for row in records
        if row.get("split") in {
            "val",
            "ergotts_test",
            "test_fallacy_heldout",
            "test_handwritten",
        }
    }

    train_fallacies = {
        row.get("fallacy_type")
        for row in records
        if row.get("split") == "train"
        and row.get("kind") == "invalid"
        and row.get("fallacy_type")
    }
    heldout_fallacies = sorted(
        set(generators.FALLACY_CATALOG) - train_fallacies
    )
    expected_heldout = {"denying_a_conjunct", "antecedent_weakening"}
    if set(heldout_fallacies) != expected_heldout:
        raise AssertionError(
            f"Unexpected held-out fallacies: {heldout_fallacies}"
        )

    valid_bases, invalid_bases = base_records()
    valid_pools = enumerate_candidates(valid_bases, excluded)
    invalid_pools = enumerate_candidates(invalid_bases, excluded)
    valid_capacity = sum(map(len, valid_pools.values()))
    invalid_capacity = sum(map(len, invalid_pools.values()))
    if valid_capacity < PER_CLASS or invalid_capacity < PER_CLASS:
        raise ValueError(
            "Insufficient candidates after canonical cross-task exclusion: "
            f"valid={valid_capacity}, invalid={invalid_capacity}."
        )

    rng = random.Random(SEED)
    valid_selected = stratified_sample(valid_pools, PER_CLASS, rng)
    invalid_selected = stratified_sample(invalid_pools, PER_CLASS, rng)
    selected = valid_selected + invalid_selected
    rng.shuffle(selected)
    exported = verify_and_export(
        selected, TEST_NAME, set(heldout_fallacies)
    )

    new_keys = {row["structure_key"] for row in exported}
    if len(new_keys) != 2 * PER_CLASS:
        raise AssertionError("Generated test contains duplicate canonical structures.")
    if new_keys & excluded:
        raise AssertionError("Generated test overlaps an existing structure.")
    if new_keys & train_val_keys:
        raise AssertionError("Generated test overlaps train/validation in any task.")
    if new_keys & existing_test_keys:
        raise AssertionError("Generated test overlaps an existing test partition.")

    labels = Counter(row["kind"] for row in exported)
    if labels != Counter({"valid": PER_CLASS, "invalid": PER_CLASS}):
        raise AssertionError(f"Unexpected class distribution: {labels}")
    heldout_rows = [
        row for row in exported if row.get("heldout_fallacy")
    ]
    valid_schemas = Counter(
        f"schema_{row['schema_id']}"
        for row in exported
        if row["kind"] == "valid"
    )
    invalid_fallacies = Counter(
        row["fallacy_type"]
        for row in exported
        if row["kind"] == "invalid"
    )
    complexity_counts = Counter(
        (row["kind"], row["complexity"]["bucket"]) for row in exported
    )

    data_path = OUTPUT / "prove_test_seed43.jsonl"
    manifest_path = OUTPUT / "prove_test_seed43_manifest.json"
    fewshot_path = OUTPUT / "few_shot_manifest.json"
    data_content = "".join(
        json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
        for row in exported
    )
    manifest = {
        "seed": SEED,
        "examples_per_class": PER_CLASS,
        "total_examples": len(exported),
        "labels": dict(sorted(labels.items())),
        "capacity_after_exclusion": {
            "valid_distinct": valid_capacity,
            "invalid_distinct": invalid_capacity,
        },
        "excluded_existing_canonical_structures": len(excluded),
        "overlap_with_train_validation_any_task": 0,
        "overlap_with_existing_test_partitions": 0,
        "heldout_fallacies_not_in_train": heldout_fallacies,
        "heldout_fallacy_test_counts": dict(
            sorted(Counter(row["fallacy_type"] for row in heldout_rows).items())
        ),
        "valid_examples_by_schema": dict(sorted(valid_schemas.items())),
        "invalid_examples_by_fallacy": dict(sorted(invalid_fallacies.items())),
        "examples_by_class_and_complexity": {
            f"{kind}:{bucket}": count
            for (kind, bucket), count in sorted(complexity_counts.items())
        },
        "complexity_definition": {
            "simple": "variables <= 3 and total formula AST nodes <= 8",
            "medium": "not simple, variables <= 5 and total formula AST nodes <= 15",
            "complex": "all remaining examples",
        },
        "test_file": data_path.name,
    }
    manifest_content = json.dumps(
        manifest, ensure_ascii=False, indent=2, sort_keys=True
    ) + "\n"
    few_shot = {
        "seed": SEED,
        "source": "sft_modular_train.jsonl",
        "examples_per_task": 2,
        "composition_by_task": {
            "extract": "two valid training examples",
            "formalize": "two valid training examples",
            "prove": "one valid and one invalid training example",
        },
        "selection": "two fixed train examples per task; excludes validation and structure-heldout test partitions; test_gen is an intentional seen-structure domain-transfer set",
        "ids_by_task": select_few_shot_ids(
            records_by_id, fewshot_excluded_keys
        ),
    }
    fewshot_content = json.dumps(
        few_shot, ensure_ascii=False, indent=2, sort_keys=True
    ) + "\n"

    write_new_or_identical(data_path, data_content)
    write_new_or_identical(manifest_path, manifest_content)
    write_new_or_identical(fewshot_path, fewshot_content)
    print(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

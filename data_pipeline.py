"""
Tubería reproducible para generar, dividir, validar y exportar el corpus.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import tempfile
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Tuple

import baseline_tools as bt
import cnl
import generators
import logic_verifier as lv


DISPLAY_NAME = {
    "modusp": "Modus Ponens",
    "modust": "Modus Tollens",
    "hypothetical_syllogism": "Hypothetical Syllogism",
    "disjunctive_syllogism": "Disjunctive Syllogism",
    "conjunction_elimination": "Conjunction Elimination",
    "conjunction_introduction": "Conjunction Introduction",
    "disjunction_introduction": "Disjunction Introduction",
    "demorgan": "De Morgan's Law",
    "double_negation_elimination": "Double Negation Elimination",
    "double_negation_introduction": "Double Negation Introduction",
    "biconditional_elimination": "Biconditional Elimination",
    "biconditional_introduction": "Biconditional Introduction",
    "explosion": "Explosion",
    "reiteration": "Reiteration",
    "conditional_proof": "Conditional Proof",
    "negation_introduction": "Negation Introduction",
    "disjunction_elimination": "Disjunction Elimination",
}

SPLIT_NAMES = (
    "train",
    "val",
    "test_gen",
    "test_fallacy_heldout",
    "ergotts_test",
    "test_handwritten",
)

FORMALIZE_ANNOTATION_EXCLUSIONS = {
    656: "natural-language premise bundles three outcomes, while the gold proof encodes a conditional chain",
    657: "natural-language premise bundles three outcomes, while the gold proof encodes a conditional chain",
    658: "natural-language premise bundles three outcomes, while the gold proof encodes a conditional chain",
    659: "natural-language premise bundles three outcomes, while the gold proof encodes a conditional chain",
}

FORMALIZE_AUGMENTATION_SCHEMAS = (2, 5, 11, 12, 17, 19, 20)


def render_proof(lines: List[Any], premises_formal: List[str]) -> str:
    rendered = []
    for idx, ln in enumerate(lines, 1):
        kind = ln.kind if hasattr(ln, "kind") else ln["kind"]
        formula = ln.formula if hasattr(ln, "formula") else ln["formula"]
        rule = ln.rule if hasattr(ln, "rule") else ln.get("rule")
        kind_text = "Original Premise" if kind == "premise" else (
            "Conclusion" if kind == "conclusion" else "Derived Step"
        )
        formula_text = lv.fmt(formula) if formula else ""
        if kind == "premise":
            rendered.append(f"{idx}. {kind_text}: {formula_text}")
        else:
            rule_text = DISPLAY_NAME.get(lv.normalize_rule_name(rule), rule or "Reiteration")
            refs = ln.refs if hasattr(ln, "refs") else ln.get("refs", [])
            citations = " and ".join(str(ref) for ref in refs)
            rendered.append(
                f"{idx}. {kind_text}: {formula_text} (From {citations}, {rule_text})"
            )
    return "\n".join(rendered)


def canonicalize_proof(proof_text: str, symbols: Dict[str, str]) -> Optional[Tuple[str, Dict[str, str]]]:
    try:
        report = lv.verify_proof(proof_text, symbols=symbols)
        if not report.ok:
            return None
        return proof_text, symbols
    except Exception:
        return None


def _rename_formula(node: Tuple, mapping: Dict[str, str]) -> Tuple:
    if node[0] == "var":
        name = node[1]
        if name not in mapping:
            mapping[name] = f"v{len(mapping)}"
        return "var", mapping[name]
    if node[0] == "not":
        return "not", _rename_formula(node[1], mapping)
    if node[0] in ("and", "or", "imp", "iff"):
        return (
            node[0],
            _rename_formula(node[1], mapping),
            _rename_formula(node[2], mapping),
        )
    return node


def argument_group_key(premises: List[str], conclusion: str) -> str:
    mapping: Dict[str, str] = {}
    parsed_premises = [lv.parse_formula(item) for item in premises]
    parsed_conclusion = lv.parse_formula(conclusion)
    renamed_premises = [
        lv.fmt(_rename_formula(formula, mapping)) for formula in parsed_premises
    ]
    renamed_conclusion = lv.fmt(_rename_formula(parsed_conclusion, mapping))
    payload = {"premises": sorted(renamed_premises), "conclusion": renamed_conclusion}
    return json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def _source_ergotts_rows(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    source_rows = []
    for row_number, row in enumerate(rows):
        if row.get("source") != "ergotts":
            continue
        required = ("text", "symbols", "premises_formal", "conclusion_formal", "proof", "id")
        missing = [field for field in required if field not in row]
        if missing:
            raise ValueError(f"Ergotts row {row_number} is missing required fields: {missing}")
        report = lv.verify_proof(row["proof"], symbols=row["symbols"])
        if not report.ok or report.argument_valid is not True:
            raise ValueError(
                f"Ergotts row {row['id']} failed proof verification: "
                f"errors={sorted(report.error_codes())}, valid={report.argument_valid}"
            )
        premises = [lv.fmt(lv.parse_formula(item)) for item in row["premises_formal"]]
        conclusion = lv.fmt(lv.parse_formula(row["conclusion_formal"]))
        source_rows.append(
            {
                **row,
                "source": "ergotts",
                "kind": "valid",
                "style": "original",
                "domain": "general",
                "premises_formal": premises,
                "conclusion_formal": conclusion,
                "structure_key": argument_group_key(premises, conclusion),
            }
        )
    if not source_rows:
        raise ValueError("No verified Ergotts source records were found in records.jsonl.")
    return source_rows


def _assign_ergotts_splits(
    rows: List[Dict[str, Any]], seed: int, val_frac: float, test_frac: float
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    groups: Dict[str, List[int]] = defaultdict(list)
    for idx, row in enumerate(rows):
        groups[row["structure_key"]].append(idx)
    keys = sorted(groups)
    if len(keys) < 3:
        raise ValueError("At least three distinct Ergotts argument structures are required.")

    shuffled_keys = list(keys)
    random.Random(seed).shuffle(shuffled_keys)
    n_test = max(1, round(len(keys) * test_frac))
    n_val = max(1, round(len(keys) * val_frac))
    if n_test + n_val >= len(keys):
        raise ValueError("Validation and test fractions leave no Ergotts training groups.")
    test_keys = set(shuffled_keys[:n_test])
    val_keys = set(shuffled_keys[n_test:n_test + n_val])
    train_keys = set(shuffled_keys[n_test + n_val:])
    if train_keys & val_keys or train_keys & test_keys or val_keys & test_keys:
        raise AssertionError("Ergotts structure groups overlap between splits.")

    split_indices = {"train": [], "val": [], "ergotts_test": []}
    for key, indices in groups.items():
        target = (
            "ergotts_test" if key in test_keys
            else "val" if key in val_keys
            else "train"
        )
        split_indices[target].extend(indices)
    for target, indices in split_indices.items():
        for idx in indices:
            rows[idx]["split"] = target

    if set(split_indices["train"]) & set(split_indices["val"]):
        raise AssertionError("Ergotts rows overlap between train and validation.")
    if set(split_indices["train"]) & set(split_indices["ergotts_test"]):
        raise AssertionError("Ergotts rows overlap between train and test.")
    if set(split_indices["val"]) & set(split_indices["ergotts_test"]):
        raise AssertionError("Ergotts rows overlap between validation and test.")
    assigned = set().union(*(set(indices) for indices in split_indices.values()))
    if assigned != set(range(len(rows))):
        raise AssertionError("Some Ergotts rows were not assigned exactly once.")

    split_payload = {
        "version": 2,
        "seed": seed,
        "parameters": {
            "val_frac": val_frac,
            "test_frac": test_frac,
            "fewshot_size": 2,
        },
        "train_idx": sorted(split_indices["train"]),
        "val_idx": sorted(split_indices["val"]),
        "test_idx": sorted(split_indices["ergotts_test"]),
        "fewshot_idx": sorted(split_indices["train"])[:2],
        "excluded_idx": [],
        "train_group_keys": sorted(train_keys),
        "val_group_keys": sorted(val_keys),
        "test_group_keys": sorted(test_keys),
    }
    return rows, split_payload


def _sample_symbols(vars_list: List[str], domain: str, rng: random.Random) -> Dict[str, str]:
    atoms = cnl.ATOM_BANK.get(domain, [])
    if len(atoms) < len(vars_list):
        raise ValueError(f"Domain '{domain}' does not have enough distinct atoms.")
    return dict(zip(vars_list, rng.sample(atoms, len(vars_list))))


def _vars_in_argument(premises: List[Tuple], conclusion: Tuple) -> List[str]:
    return sorted(
        set(lv.variables(conclusion)).union(
            *(lv.variables(premise) for premise in premises)
        )
    )


def _verify_cnl_record(record: Dict[str, Any]) -> None:
    symbols = record["symbols"]
    for premise_nl, premise_formal in zip(
        record["premises_nl"], record["premises_formal"]
    ):
        expected = lv.parse_formula(premise_formal)
        if cnl.parse_cnl(premise_nl, symbols) != expected:
            raise ValueError(f"CNL premise failed round-trip for record {record['id']}.")
    if cnl.parse_cnl(record["conclusion_nl"], symbols) != lv.parse_formula(
        record["conclusion_formal"]
    ):
        raise ValueError(f"CNL conclusion failed round-trip for record {record['id']}.")


def _valid_record(
    idx: int,
    split: str,
    schema_id: int,
    domain: str,
    noise_count: int,
    seed: int,
    rng: random.Random,
) -> Dict[str, Any]:
    spec = generators.generate_valid_proof(rng, {"schema_ids": [schema_id]})
    variables = _vars_in_argument(spec.premises, spec.conclusion)
    symbols = _sample_symbols(variables, domain, rng)
    premises_nl = [cnl.realize(formula, symbols) for formula in spec.premises]
    conclusion_nl = cnl.realize(spec.conclusion, symbols)
    text = cnl.assemble_text(premises_nl, conclusion_nl, rng, noise_count)
    premises_formal = [lv.fmt(formula) for formula in spec.premises]
    conclusion_formal = lv.fmt(spec.conclusion)
    record_id = hashlib.sha1(
        f"{seed}|valid|{split}|{idx}|{text}".encode("utf-8")
    ).hexdigest()
    record = {
        "id": record_id,
        "source": "generated",
        "kind": "valid",
        "style": "cnl",
        "domain": domain,
        "text": text,
        "n_noise": noise_count,
        "symbols": symbols,
        "premises_nl": premises_nl,
        "conclusion_nl": conclusion_nl,
        "premises_formal": premises_formal,
        "conclusion_formal": conclusion_formal,
        "proof": spec.proof,
        "claimed_proof": None,
        "countermodel": None,
        "fallacy_type": None,
        "schema_id": schema_id,
        "structure_key": argument_group_key(premises_formal, conclusion_formal),
        "split": split,
    }
    report = lv.verify_proof(record["proof"], symbols=symbols)
    if not report.ok or report.argument_valid is not True:
        raise ValueError(
            f"Generated valid proof failed verification: {schema_id}, "
            f"errors={sorted(report.error_codes())}"
        )
    _verify_cnl_record(record)
    return record


def _invalid_record(
    idx: int,
    split: str,
    fallacy_type: str,
    domain: str,
    noise_count: int,
    seed: int,
    rng: random.Random,
) -> Dict[str, Any]:
    invalid = generators.generate_invalid_from_schema(rng, fallacy_type)
    variables = _vars_in_argument(invalid["premises"], invalid["conclusion"])
    symbols = _sample_symbols(variables, domain, rng)
    premises_nl = [cnl.realize(formula, symbols) for formula in invalid["premises"]]
    conclusion_nl = cnl.realize(invalid["conclusion"], symbols)
    text = cnl.assemble_text(premises_nl, conclusion_nl, rng, noise_count)
    record_id = hashlib.sha1(
        f"{seed}|invalid|{split}|{idx}|{text}".encode("utf-8")
    ).hexdigest()
    record = {
        "id": record_id,
        "source": "generated",
        "kind": "invalid",
        "style": "cnl",
        "domain": domain,
        "text": text,
        "n_noise": noise_count,
        "symbols": symbols,
        "premises_nl": premises_nl,
        "conclusion_nl": conclusion_nl,
        "premises_formal": invalid["premises_formal"],
        "conclusion_formal": invalid["conclusion_formal"],
        "proof": None,
        "claimed_proof": invalid["claimed_proof"],
        "countermodel": invalid["countermodel"],
        "fallacy_type": fallacy_type,
        "schema_id": None,
        "structure_key": argument_group_key(
            invalid["premises_formal"], invalid["conclusion_formal"]
        ),
        "split": split,
    }
    valid, countermodel = lv.entails(
        invalid["premises"], invalid["conclusion"]
    )
    if valid or countermodel is None:
        raise ValueError(f"Generated invalid argument was not falsified: {fallacy_type}.")
    if any(not lv.evaluate(item, countermodel) for item in invalid["premises"]):
        raise ValueError(f"Countermodel does not satisfy all premises: {fallacy_type}.")
    if lv.evaluate(invalid["conclusion"], countermodel):
        raise ValueError(f"Countermodel does not falsify the conclusion: {fallacy_type}.")
    _verify_cnl_record(record)
    return record


def _manual_records() -> List[Dict[str, Any]]:
    type_by_id = {
        "F1": "affirming_the_consequent",
        "F2": "denying_the_antecedent",
        "F3": "affirming_a_disjunct",
        "F4": "converse",
        "F5": "shared_consequent",
        "F6": "missing_premise_chain",
    }
    valid_rules = {"C1": "Modus Ponens", "C2": "Modus Tollens", "C3": "Disjunctive Syllogism"}
    records = []
    for item in bt.FALLACY_SET:
        premises = [lv.fmt(lv.parse_formula(formula)) for formula in item["premises"]]
        conclusion = lv.fmt(lv.parse_formula(item["conclusion"]))
        parsed_premises = [lv.parse_formula(formula) for formula in premises]
        parsed_conclusion = lv.parse_formula(conclusion)
        valid, countermodel = lv.entails(parsed_premises, parsed_conclusion)
        if valid is not item["valid"]:
            raise ValueError(f"Manual benchmark label mismatch for {item['id']}.")
        proof = None
        if valid:
            rule = valid_rules[item["id"]]
            refs = " and ".join(str(idx) for idx in range(1, len(premises) + 1))
            proof = "\n".join(
                [
                    *[
                        f"{idx}. Original Premise: {formula}"
                        for idx, formula in enumerate(premises, 1)
                    ],
                    f"{len(premises) + 1}. Conclusion: {conclusion} (From {refs}, {rule})",
                ]
            )
            report = lv.verify_proof(proof, symbols=item["symbols"])
            if not report.ok or report.argument_valid is not True:
                raise ValueError(f"Manual valid proof failed verification for {item['id']}.")
        records.append(
            {
                "id": f"manual-{item['id'].lower()}",
                "source": "handwritten",
                "kind": "valid" if valid else "invalid",
                "style": "manual",
                "domain": "general",
                "text": item["text"],
                "n_noise": -1,
                "symbols": item["symbols"],
                "premises_nl": None,
                "conclusion_nl": None,
                "premises_formal": premises,
                "conclusion_formal": conclusion,
                "proof": proof,
                "claimed_proof": None,
                "countermodel": countermodel,
                "fallacy_type": None if valid else type_by_id[item["id"]],
                "schema_id": None,
                "structure_key": argument_group_key(premises, conclusion),
                "split": "test_handwritten",
            }
        )
    return records


def _end2end_example(record: Dict[str, Any], split: str) -> Dict[str, Any]:
    target = {
        "symbols": record["symbols"],
        "proof": record["proof"],
        "valid_claim": record["kind"] == "valid",
    }
    if record["kind"] == "invalid":
        target["fallacy_type"] = record["fallacy_type"]
        target["countermodel"] = record["countermodel"]
    return {
        "id": record["id"],
        "split": split,
        "task": "end2end",
        "messages": [
            {"role": "user", "content": f"<task>end2end</task>\n{record['text']}"},
            {"role": "assistant", "content": json.dumps(target, ensure_ascii=False)},
        ],
    }


def _prove_example(record: Dict[str, Any], split_name: str = "train") -> Dict[str, Any]:
    premises = record["premises_formal"]
    conclusion = record["conclusion_formal"]
    prompt = (
        "<task>prove</task>\nPREMISES:\n"
        + "\n".join(f"{idx}. {premise}" for idx, premise in enumerate(premises, 1))
        + f"\nCONCLUSION:\n{conclusion}"
    )
    target: Dict[str, Any] = {"valid": record["kind"] == "valid"}
    if record["kind"] == "valid":
        target["proof"] = record["proof"]
    else:
        target["fallacy_type"] = record["fallacy_type"]
        target["countermodel"] = record["countermodel"]
    return {
        "id": record["id"],
        "split": split_name,
        "task": "prove",
        "messages": [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": json.dumps(target, ensure_ascii=False)},
        ],
    }


def _extract_example(record: Dict[str, Any], split_name: str = "train") -> Dict[str, Any]:
    symbol_items = sorted(
        record["symbols"].items(),
        key=lambda item: (item[1].casefold(), item[0]),
    )
    if len(symbol_items) > 26:
        raise ValueError("Extraction examples cannot contain more than 26 symbols.")
    conclusion = record["conclusion_nl"].strip()
    if conclusion:
        conclusion = conclusion[0].upper() + conclusion[1:]
    target = {
        "symbols": {
            chr(ord("a") + idx): description
            for idx, (_, description) in enumerate(symbol_items)
        },
        "premises": record["premises_nl"],
        "conclusion": conclusion,
    }
    return {
        "id": record["id"],
        "split": split_name,
        "task": "extract",
        "messages": [
            {"role": "user", "content": f"<task>extract</task>\n{record['text']}"},
            {"role": "assistant", "content": json.dumps(target, ensure_ascii=False)},
        ],
    }


def _formalize_example(record: Dict[str, Any], split_name: str = "train") -> Dict[str, Any]:
    prompt = (
        "<task>formalize</task>\nSYMBOLS:\n"
        + "\n".join(f"{key}: {value}" for key, value in record["symbols"].items())
        + "\nPREMISES:\n"
        + "\n".join(
            f"{idx}. {premise}"
            for idx, premise in enumerate(record["premises_nl"], 1)
        )
        + f"\nCONCLUSION:\n{record['conclusion_nl']}"
    )
    target = {
        "premises": record["premises_formal"],
        "conclusion": record["conclusion_formal"],
    }
    return {
        "id": record["id"],
        "split": split_name,
        "task": "formalize",
        "messages": [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": json.dumps(target, ensure_ascii=False)},
        ],
    }


def _deduplicate_task_examples(
    rows: List[Dict[str, Any]], task: str
) -> List[Dict[str, Any]]:
    selected: Dict[str, Dict[str, Any]] = {}
    for row in rows:
        if row.get("task") != task:
            raise ValueError(f"Expected {task} example, got {row.get('task')!r}.")
        prompt = row["messages"][0]["content"]
        target = row["messages"][1]["content"]
        previous = selected.get(prompt)
        if previous is not None:
            if previous["messages"][1]["content"] != target:
                raise AssertionError(
                    f"Conflicting {task} targets for an identical prompt."
                )
            continue
        selected[prompt] = row
    return list(selected.values())


def _write_jsonl_atomic(path: str, rows: List[Dict[str, Any]]) -> None:
    temporary_path = f"{path}.tmp"
    try:
        with open(temporary_path, "w", encoding="utf-8", newline="\n") as stream:
            for row in rows:
                serialized = json.dumps(row, ensure_ascii=False)
                json.loads(serialized)
                stream.write(serialized + "\n")
        os.replace(temporary_path, path)
    except Exception:
        if os.path.exists(temporary_path):
            os.remove(temporary_path)
        raise


def _write_json_atomic(path: str, value: Dict[str, Any]) -> None:
    temporary_path = f"{path}.tmp"
    try:
        with open(temporary_path, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        os.replace(temporary_path, path)
    except Exception:
        if os.path.exists(temporary_path):
            os.remove(temporary_path)
        raise


def _validate_corpus(
    records: List[Dict[str, Any]],
    train_sft: List[Dict[str, Any]],
    eval_sft: List[Dict[str, Any]],
    holdout_domains: List[str],
    holdout_fallacies: List[str],
) -> Dict[str, Any]:
    ids = [record["id"] for record in records]
    if len(ids) != len(set(ids)):
        raise AssertionError("Record IDs are not unique.")
    grouped_splits: Dict[str, set] = defaultdict(set)
    for record in records:
        if record["source"] == "ergotts":
            grouped_splits[record["structure_key"]].add(record["split"])
    leaking_source_groups = {
        key: splits for key, splits in grouped_splits.items() if len(splits) > 1
    }
    if leaking_source_groups:
        raise AssertionError(
            f"Ergotts structures cross splits: {list(leaking_source_groups)[:5]}"
        )

    for record in records:
        if record["source"] == "generated" and record["split"] in ("train", "val"):
            if record["domain"] in holdout_domains:
                raise AssertionError("A held-out domain occurs in train or validation.")
            if record["fallacy_type"] in holdout_fallacies:
                raise AssertionError("A held-out fallacy occurs in train or validation.")
        if record["split"] == "test_gen":
            if record["kind"] == "valid":
                if record["schema_id"] not in range(21, 25):
                    raise AssertionError("A seen valid schema occurs in test_gen.")
                if record["domain"] not in holdout_domains:
                    raise AssertionError("test_gen valid examples need held-out domains.")
            elif record["fallacy_type"] in holdout_fallacies:
                raise AssertionError("Held-out fallacies must not occur in test_gen.")
        if record["split"] == "test_fallacy_heldout":
            if record["fallacy_type"] not in holdout_fallacies:
                raise AssertionError("test_fallacy_heldout contains a seen fallacy.")
            if record["domain"] in holdout_domains:
                raise AssertionError("Fallacy holdout must use seen domains.")

    train_ids = {row["id"] for row in train_sft}
    eval_ids = {row["id"] for row in eval_sft}
    if train_ids & eval_ids:
        raise AssertionError("Training SFT examples overlap evaluation examples.")
    if any(row["split"] != "train" for row in train_sft):
        raise AssertionError("A non-training row appears in an SFT training export.")
    train_records = [row for row in records if row["split"] == "train" and row["source"] == "generated"]
    class_counts = Counter(row["kind"] for row in train_records)
    end2end_counts = Counter(
        json.loads(row["messages"][1]["content"])["valid_claim"]
        for row in train_sft
        if row["task"] == "end2end"
    )
    if end2end_counts[True] != end2end_counts[False]:
        raise AssertionError("End-to-end SFT training export is not class balanced.")
    noise_counts: Dict[Tuple[str, str], Counter] = defaultdict(Counter)
    for row in records:
        if row["source"] == "generated":
            noise_counts[(row["split"], row["kind"])][row["n_noise"]] += 1
    for (split, kind), counts in noise_counts.items():
        if counts and max(counts.values()) - min(counts.values()) > 1:
            raise AssertionError(f"Noise distribution differs by more than one for {split}/{kind}.")

    return {
        "records": len(records),
        "source_counts": dict(Counter(row["source"] for row in records)),
        "counts_by_split": {
            split: dict(Counter(
                row["kind"] for row in records if row["split"] == split
            ))
            for split in SPLIT_NAMES
        },
        "synthetic_train_counts": dict(class_counts),
        "balanced_end2end_train_counts": {
            "valid": end2end_counts[True],
            "invalid": end2end_counts[False],
        },
        "unique_valid_train_schemas": len({
            row["schema_id"] for row in train_records if row["kind"] == "valid"
        }),
        "unique_train_fallacies": len({
            row["fallacy_type"] for row in train_records if row["kind"] == "invalid"
        }),
        "sft_train_counts": dict(Counter(row["task"] for row in train_sft)),
    }


def rebuild_corpus(
    input_records_path: str = "data/processed/records.jsonl",
    output_dir: str = "data/processed",
    seed: int = 42,
    n_valid_generated: int = 300,
    n_invalid: int = 1600,
    holdout_domains: Optional[List[str]] = None,
    holdout_fallacy_types: Optional[List[str]] = None,
    val_frac: float = 0.1,
    test_frac: float = 0.2,
) -> Dict[str, Any]:
    if n_valid_generated < 5 or n_invalid < 4:
        raise ValueError("At least 5 valid and 4 invalid synthetic examples are required.")
    if not 0 < val_frac < 1 or not 0 < test_frac < 1 or val_frac + test_frac >= 1:
        raise ValueError("Validation and test fractions must be positive and sum to less than 1.")

    holdout_domains = list(holdout_domains or ["chemistry", "law"])
    holdout_fallacy_types = list(
        holdout_fallacy_types or ["denying_a_conjunct", "antecedent_weakening"]
    )
    unknown_domains = set(holdout_domains).difference(cnl.ATOM_BANK)
    unknown_fallacies = set(holdout_fallacy_types).difference(generators.FALLACY_CATALOG)
    if unknown_domains or unknown_fallacies:
        raise ValueError(
            f"Unknown holdouts: domains={sorted(unknown_domains)}, "
            f"fallacies={sorted(unknown_fallacies)}"
        )
    seen_domains = sorted(set(cnl.ATOM_BANK).difference(holdout_domains))
    seen_fallacies = sorted(set(generators.FALLACY_CATALOG).difference(holdout_fallacy_types))
    if not seen_domains or not seen_fallacies:
        raise ValueError("At least one seen domain and one seen fallacy are required.")

    with open(input_records_path, "r", encoding="utf-8") as stream:
        input_rows = [json.loads(line) for line in stream if line.strip()]
    source_rows = _source_ergotts_rows(input_rows)
    source_rows, source_splits = _assign_ergotts_splits(
        source_rows, seed, val_frac, test_frac
    )

    rng = random.Random(seed)
    generated_rows: List[Dict[str, Any]] = []
    noise_position: Dict[Tuple[str, str], int] = defaultdict(int)

    n_valid_test = max(1, round(n_valid_generated * 0.2))
    n_valid_val = max(1, round(n_valid_generated * 0.1))
    n_valid_train = n_valid_generated - n_valid_test - n_valid_val
    if n_valid_train < 1:
        raise ValueError("Valid generation count leaves no training examples.")
    valid_specs = [
        ("train", n_valid_train, list(range(1, 21)), seen_domains),
        ("val", n_valid_val, list(range(1, 21)), seen_domains),
        ("test_gen", n_valid_test, list(range(21, 25)), holdout_domains),
    ]
    valid_idx = 0
    for split, count, schema_ids, domains in valid_specs:
        for local_idx in range(count):
            schema_id = schema_ids[local_idx % len(schema_ids)]
            noise_key = (split, "valid")
            noise_count = noise_position[noise_key] % 3
            noise_position[noise_key] += 1
            generated_rows.append(
                _valid_record(
                    valid_idx,
                    split,
                    schema_id,
                    rng.choice(domains),
                    noise_count,
                    seed,
                    rng,
                )
            )
            valid_idx += 1

    n_invalid_test_gen = max(1, round(n_invalid * 0.1))
    n_invalid_test_fallacy = max(1, round(n_invalid * 0.1))
    n_invalid_val = max(1, round(n_invalid * 0.1))
    n_invalid_train = (
        n_invalid - n_invalid_test_gen - n_invalid_test_fallacy - n_invalid_val
    )
    if n_invalid_train < 1:
        raise ValueError("Invalid generation count leaves no training examples.")
    invalid_specs = [
        ("train", n_invalid_train, seen_fallacies, seen_domains),
        ("val", n_invalid_val, seen_fallacies, seen_domains),
        ("test_gen", n_invalid_test_gen, seen_fallacies, holdout_domains),
        (
            "test_fallacy_heldout",
            n_invalid_test_fallacy,
            holdout_fallacy_types,
            seen_domains,
        ),
    ]
    invalid_idx = 0
    for split, count, fallacy_types, domains in invalid_specs:
        for local_idx in range(count):
            fallacy_type = fallacy_types[local_idx % len(fallacy_types)]
            noise_key = (split, "invalid")
            noise_count = noise_position[noise_key] % 3
            noise_position[noise_key] += 1
            generated_rows.append(
                _invalid_record(
                    invalid_idx,
                    split,
                    fallacy_type,
                    rng.choice(domains),
                    noise_count,
                    seed,
                    rng,
                )
            )
            invalid_idx += 1

    manual_rows = _manual_records()
    records = source_rows + generated_rows + manual_rows
    if len({row["id"] for row in records}) != len(records):
        raise AssertionError("Record ID collision during corpus generation.")

    generated_train = [
        row for row in generated_rows if row["split"] == "train"
    ]
    valid_train = [row for row in generated_train if row["kind"] == "valid"]
    invalid_train = [row for row in generated_train if row["kind"] == "invalid"]
    balanced_count = min(len(valid_train), len(invalid_train))
    rng.shuffle(valid_train)
    rng.shuffle(invalid_train)
    balanced_train = valid_train[:balanced_count] + invalid_train[:balanced_count]
    rng.shuffle(balanced_train)

    sft_extract = [_extract_example(row) for row in generated_train]
    sft_formalize = [_formalize_example(row) for row in generated_train]
    sft_end2end = [_end2end_example(row, "train") for row in balanced_train]

    valid_by_schema: Dict[int, Dict[str, Any]] = {}
    invalid_by_type: Dict[str, Dict[str, Any]] = {}
    for row in generated_train:
        if row["kind"] == "valid":
            valid_by_schema.setdefault(row["schema_id"], row)
        else:
            invalid_by_type.setdefault(row["fallacy_type"], row)
    prove_count = min(len(valid_by_schema), len(invalid_by_type))
    prove_valid = [valid_by_schema[key] for key in sorted(valid_by_schema)[:prove_count]]
    prove_invalid = [invalid_by_type[key] for key in sorted(invalid_by_type)[:prove_count]]
    sft_prove = [_prove_example(row) for row in prove_valid + prove_invalid]

    evaluation_splits = {
        "val",
        "test_gen",
        "test_fallacy_heldout",
        "ergotts_test",
        "test_handwritten",
    }
    eval_records = [row for row in records if row["split"] in evaluation_splits]
    eval_end2end = [_end2end_example(row, row["split"]) for row in eval_records]
    diagnostics = _validate_corpus(
        records,
        sft_extract + sft_formalize + sft_prove + sft_end2end,
        eval_end2end,
        holdout_domains,
        holdout_fallacy_types,
    )

    split_map = {name: [] for name in (*SPLIT_NAMES, "excluded")}
    for record in records:
        split_map[record["split"]].append(record["id"])
    split_map["excluded"] = []
    output_payload = {
        "version": 2,
        "seed": seed,
        "parameters": {
            "n_valid_generated": n_valid_generated,
            "n_invalid": n_invalid,
            "val_frac": val_frac,
            "test_frac": test_frac,
            "holdout_domains": holdout_domains,
            "holdout_fallacy_types": holdout_fallacy_types,
        },
        "diagnostics": diagnostics,
        "splits": split_map,
    }
    source_splits["parameters"]["holdout_domains"] = holdout_domains
    source_splits["parameters"]["holdout_fallacy_types"] = holdout_fallacy_types

    card = f"""# Data Card: Propositional Logic Corpus

## Purpose

Training and evaluation data for natural-language formalization, proof generation, and validity classification in propositional logic.

## Provenance and generation

- Ergotts rows in the base corpus are recovered from `records.jsonl`; the modular exports re-audit and align them against `output_proofs_divided.json`. No network download is required.
- Synthetic natural-language examples are generated from 24 verified valid proof schemas and {len(generators.FALLACY_CATALOG)} invalid argument schemas. Every valid proof is checked with `verify_proof`; every invalid argument includes a countermodel checked against all premises and the conclusion.
- Synthetic CNL premises and conclusions are round-tripped through the CNL parser. Noise is sampled at matched rates across valid and invalid examples.
- A separate nine-item manually authored benchmark is kept in `test_handwritten` and excluded from every training export.

## Splits and leakage controls

- Ergotts paraphrases are assigned together by canonical premise/conclusion structure to train, validation, or `ergotts_test`.
- `test_gen` contains valid schemas 21–24 in held-out domains ({", ".join(holdout_domains)}) plus seen fallacy types in those domains.
- `test_fallacy_heldout` contains only held-out fallacy types ({", ".join(holdout_fallacy_types)}) in seen domains.
- SFT files contain training examples only. End-to-end and proof training exports are class-balanced; evaluation examples are kept in separate `eval_*.jsonl` files.
- Base SFT exports use generated CNL records. Modular extraction and formalization exports additionally use aligned Ergotts train rows; the `prove` module uses verifier-checked formal examples.
- `../raw/output_proofs_divided.json` is re-audited on each modular generation; records rejected by the gold proof audit are not used.

## Base corpus counts before modular proof augmentation

```json
{json.dumps(diagnostics, ensure_ascii=False, indent=2)}
```

## Files and regeneration

- `records.jsonl`: complete record-level corpus with split labels and verification metadata.
- `splits.json`: group-safe Ergotts source indices.
- `data_splits.json`: record IDs grouped by split.
- `sft_extract.jsonl`, `sft_formalize.jsonl`, `sft_prove.jsonl`, `sft_end2end.jsonl`: train-only SFT exports.
- `eval_*.jsonl`: validation and test targets; never include these files in training.
- `data_card.md`: this documentation.

Run the final generation cell in `03_datos.ipynb` from the workspace root. It rebuilds the base corpus and modular exports from local files without network access.
"""
    os.makedirs(output_dir, exist_ok=True)
    output_path = lambda name: os.path.join(output_dir, name)
    _write_jsonl_atomic(output_path("records.jsonl"), records)
    _write_json_atomic(output_path("splits.json"), source_splits)
    _write_json_atomic(output_path("data_splits.json"), output_payload)
    for filename, rows in (
        ("sft_extract.jsonl", sft_extract),
        ("sft_formalize.jsonl", sft_formalize),
        ("sft_prove.jsonl", sft_prove),
        ("sft_end2end.jsonl", sft_end2end),
        ("eval_end2end.jsonl", eval_end2end),
    ):
        _write_jsonl_atomic(output_path(filename), rows)
    card_tmp = output_path("data_card.md.tmp")
    try:
        with open(card_tmp, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(card)
        os.replace(card_tmp, output_path("data_card.md"))
    except Exception:
        if os.path.exists(card_tmp):
            os.remove(card_tmp)
        raise
    return diagnostics


def _parse_ergotts_annotations(row: Dict[str, Any]) -> Tuple[Optional[List[str]], Optional[str]]:
    source = row.get("premises_and_conclusions")
    if not isinstance(source, str):
        return None, None
    premise_matches = re.findall(
        r"Premise\s*\d*\s*:\s*(.*?)(?=\s*Premise\s*\d*\s*:|\s*Conclusion\s*:|$)",
        source,
        flags=re.IGNORECASE | re.DOTALL,
    )
    conclusion_match = re.search(
        r"Conclusion\s*:\s*(.*)$", source, flags=re.IGNORECASE | re.DOTALL
    )
    if conclusion_match is None:
        return None, None
    premises = [item.strip() for item in premise_matches if item.strip()]
    conclusion = conclusion_match.group(1).strip()
    while True:
        normalized = re.sub(
            r"^(?:Therefore|Hence|Thus|It follows that|We can conclude that|We conclude that)\s*,?\s*",
            "",
            conclusion,
            flags=re.IGNORECASE,
        )
        if normalized == conclusion:
            break
        conclusion = normalized
    conclusion = conclusion.strip().rstrip(".")
    return premises, conclusion


def _annotate_ergotts_rows(
    records: List[Dict[str, Any]], raw_source_path: str
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    with open(raw_source_path, "r", encoding="utf-8") as stream:
        raw_rows = json.load(stream)
    if not isinstance(raw_rows, list):
        raise ValueError("The raw Ergotts source must be a JSON array.")

    proof_inputs = [
        {
            "idx": idx,
            "natural_language_argument": row["natural_language_argument"],
            "propositional_logic_proof": row["propositional_logic_proof"],
            "symbols": row.get("symbols", {}),
        }
        for idx, row in enumerate(raw_rows)
        if isinstance(row, dict)
        and "natural_language_argument" in row
        and "propositional_logic_proof" in row
    ]
    audits = bt.gold_audit(proof_inputs)
    accepted_raw: Dict[str, Tuple[int, Dict[str, Any]]] = {}
    rejected = 0
    for audit in audits:
        raw_idx = audit["idx"]
        row = raw_rows[raw_idx]
        if not audit["ok"]:
            rejected += 1
            continue
        row_id = hashlib.sha1(
            f"ergotts_{raw_idx}_{row['natural_language_argument']}".encode("utf-8")
        ).hexdigest()
        accepted_raw[row_id] = (raw_idx, row)

    source_records = [row for row in records if row.get("source") == "ergotts"]
    source_ids = {row["id"] for row in source_records}
    if source_ids != set(accepted_raw):
        missing_raw = sorted(source_ids.difference(accepted_raw))
        missing_records = sorted(set(accepted_raw).difference(source_ids))
        raise ValueError(
            "Raw Ergotts rows do not match the previously accepted source records: "
            f"missing_raw={len(missing_raw)}, missing_records={len(missing_records)}."
        )

    aligned_count = 0
    mismatched_count = 0
    for record in source_records:
        raw_idx, raw_row = accepted_raw[record["id"]]
        if raw_row["propositional_logic_proof"] != record["proof"]:
            raise ValueError(f"Raw proof does not match archived record {record['id']}.")
        premises_nl, conclusion_nl = _parse_ergotts_annotations(raw_row)
        formal_premises = record["premises_formal"]
        formula_variables = set()
        for formula in [*formal_premises, record["conclusion_formal"]]:
            formula_variables.update(lv.variables(lv.parse_formula(formula)))
        annotation_aligned = (
            premises_nl is not None
            and conclusion_nl is not None
            and len(premises_nl) == len(formal_premises)
            and set(raw_row.get("symbols", {})) == formula_variables
            and all(premise.strip() for premise in premises_nl)
        )
        record["raw_source_idx"] = raw_idx
        record["premises_nl"] = premises_nl if annotation_aligned else None
        record["conclusion_nl"] = conclusion_nl if annotation_aligned else None
        record["annotation_aligned"] = annotation_aligned
        record["symbols"] = raw_row["symbols"]
        if annotation_aligned:
            aligned_count += 1
        else:
            mismatched_count += 1

    source_groups: Dict[str, set] = defaultdict(set)
    for row in source_records:
        source_groups[row["structure_key"]].add(row["split"])
    if any(len(splits) != 1 for splits in source_groups.values()):
        raise AssertionError("An Ergotts structure group crosses source splits.")
    return records, {
        "raw_rows": len(raw_rows),
        "accepted_rows": len(accepted_raw),
        "rejected_rows": rejected,
        "annotation_aligned_rows": aligned_count,
        "annotation_mismatched_rows": mismatched_count,
        "source_structure_groups": len(source_groups),
    }


def _substitute_ast(node: Tuple, mapping: Dict[str, Tuple]) -> Tuple:
    if node[0] == "var":
        return mapping[node[1]]
    if node[0] == "not":
        return "not", _substitute_ast(node[1], mapping)
    if node[0] in ("and", "or", "imp", "iff"):
        return (
            node[0],
            _substitute_ast(node[1], mapping),
            _substitute_ast(node[2], mapping),
        )
    return node


def _substitute_proof_text(proof_text: str, mapping: Dict[str, Tuple]) -> str:
    substituted_lines = []
    for line in proof_text.splitlines():
        prefix, separator, body = line.partition(": ")
        if not separator:
            substituted_lines.append(line)
            continue
        justification = re.search(
            r"\s+\((?:From|Reiteration)[^()]*\)\s*$", body
        )
        if justification:
            formula_text = body[:justification.start()]
            suffix = body[justification.start():]
        else:
            formula_text = body
            suffix = ""
        formula_text = re.sub(
            r"(?<![A-Za-z])([a-z])(?![A-Za-z])",
            lambda match: f"({lv.fmt(mapping[match.group(1)])})",
            formula_text,
        )
        substituted_lines.append(f"{prefix}: {formula_text}{suffix}")
    return "\n".join(substituted_lines)


def _formula_substitution(
    variables: List[str], variant_index: int
) -> Dict[str, Tuple]:
    fresh_variables = [
        letter for letter in "abcdefghijklmnopqrstuvwxyz" if letter not in variables
    ]
    if len(fresh_variables) < 3 * len(variables):
        raise ValueError("Not enough fresh propositional variables for substitution.")
    mapping: Dict[str, Tuple] = {}
    for position, variable in enumerate(variables):
        first = ("var", fresh_variables[position * 3])
        second = ("var", fresh_variables[position * 3 + 1])
        third = ("var", fresh_variables[position * 3 + 2])
        choice = (variant_index // (6 ** position)) % 6
        if choice == 0:
            replacement = first
        elif choice == 1:
            replacement = ("imp", first, second)
        elif choice == 2:
            replacement = ("iff", first, second)
        elif choice == 3:
            replacement = ("imp", first, ("iff", second, third))
        elif choice == 4:
            replacement = ("iff", ("imp", first, second), third)
        else:
            replacement = ("imp", ("iff", first, second), first)
        mapping[variable] = replacement
    return mapping


def _make_proof_variant(
    record: Dict[str, Any],
    variant_index: int,
    domain: str,
    seed: int,
    rng: random.Random,
) -> Dict[str, Any]:
    premises_ast = [
        lv.parse_formula(formula) for formula in record["premises_formal"]
    ]
    conclusion_ast = lv.parse_formula(record["conclusion_formal"])
    proof_text = record["proof"] if record["kind"] == "valid" else record["claimed_proof"]
    report = lv.verify_proof(proof_text) if proof_text else None
    variables = set()
    for formula in [*premises_ast, conclusion_ast]:
        variables.update(lv.variables(formula))
    if report:
        for line in report.lines:
            if line.formula is not None:
                variables.update(lv.variables(line.formula))
    sorted_variables = sorted(variables)
    mapping = _formula_substitution(sorted_variables, variant_index)
    premises = [lv.fmt(_substitute_ast(formula, mapping)) for formula in premises_ast]
    conclusion = lv.fmt(_substitute_ast(conclusion_ast, mapping))
    proof_variant = (
        _substitute_proof_text(proof_text, mapping)
        if proof_text
        else None
    )
    variables_after = sorted(
        set(lv.variables(lv.parse_formula(conclusion))).union(
            *(set(lv.variables(lv.parse_formula(item))) for item in premises)
        )
    )
    if len(variables_after) > lv.MAX_VARS:
        raise ValueError("A substituted proof exceeds the verifier variable limit.")
    symbols = {variable: f"proposition {variable}" for variable in variables_after}
    record_id = hashlib.sha1(
        f"proof-variant|{record['id']}|{variant_index}|{premises}|{conclusion}".encode(
            "utf-8"
        )
    ).hexdigest()
    result = {
        "id": record_id,
        "source": "generated_proof",
        "kind": record["kind"],
        "style": "formal_substitution",
        "domain": domain,
        "text": None,
        "n_noise": None,
        "symbols": symbols,
        "premises_nl": None,
        "conclusion_nl": None,
        "premises_formal": premises,
        "conclusion_formal": conclusion,
        "proof": proof_variant if record["kind"] == "valid" else None,
        "claimed_proof": proof_variant if record["kind"] == "invalid" else None,
        "countermodel": None,
        "fallacy_type": record.get("fallacy_type"),
        "schema_id": record.get("schema_id"),
        "structure_key": argument_group_key(premises, conclusion),
        "split": "train",
        "task_scope": "prove",
        "parent_id": record["id"],
        "proof_variant_index": variant_index,
    }
    if record["kind"] == "valid":
        checked = lv.verify_proof(result["proof"], symbols=symbols)
        if not checked.ok or checked.argument_valid is not True:
            raise ValueError(
                f"Substituted valid proof failed verification: {record['id']} "
                f"variant={variant_index}, errors={sorted(checked.error_codes())}"
            )
    else:
        premise_nodes = [lv.parse_formula(item) for item in premises]
        conclusion_node = lv.parse_formula(conclusion)
        valid, countermodel = lv.entails(premise_nodes, conclusion_node)
        if valid or countermodel is None:
            raise ValueError(
                f"Substituted invalid example became valid: {record['id']} "
                f"variant={variant_index}."
            )
        if any(not lv.evaluate(item, countermodel) for item in premise_nodes):
            raise ValueError("Substituted countermodel does not satisfy all premises.")
        if lv.evaluate(conclusion_node, countermodel):
            raise ValueError("Substituted countermodel does not falsify the conclusion.")
        result["countermodel"] = countermodel
    return result


def _one_per_structure(rows: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    selected: Dict[str, Dict[str, Any]] = {}
    for row in rows:
        key = row["structure_key"]
        current = selected.get(key)
        current_lines = len(((current or {}).get("proof") or "").splitlines())
        candidate_lines = len((row.get("proof") or "").splitlines())
        if current is None or candidate_lines > current_lines:
            selected[key] = row
    return selected


def build_modular_datasets(
    raw_source_path: str = "data/raw/output_proofs_divided.json",
    records_path: str = "data/processed/records.jsonl",
    output_dir: str = "data/processed",
    seed: int = 42,
    valid_variants_per_schema: int = 20,
    invalid_variants_per_fallacy: int = 30,
    target_prove_examples_per_class: int = 250,
    target_prove_validation_per_class: int = 50,
) -> Dict[str, Any]:
    if target_prove_validation_per_class < 1:
        raise ValueError("Proof validation needs at least one example per class.")
    for path in (raw_source_path, records_path):
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Required local dataset file not found: {path}")
    with open(records_path, "r", encoding="utf-8") as stream:
        records = [json.loads(line) for line in stream if line.strip()]
    records = [
        row for row in records
        if row.get("source") != "generated_proof"
        and row.get("task_scope") != "formalize"
    ]
    records, source_diagnostics = _annotate_ergotts_rows(records, raw_source_path)
    rng = random.Random(seed)
    heldout_domains = ["chemistry", "law"]
    seen_domains = sorted(set(cnl.ATOM_BANK).difference(heldout_domains))
    seen_fallacies = sorted(
        set(generators.FALLACY_CATALOG)
        .difference({"denying_a_conjunct", "antecedent_weakening"})
    )

    source_rows = [row for row in records if row.get("source") == "ergotts"]
    generated_rows = [
        row for row in records
        if row.get("source") == "generated"
        and row.get("task_scope") not in {"prove", "formalize"}
    ]
    extractable = lambda row: (
        row.get("premises_nl") is not None
        and row.get("conclusion_nl") is not None
        and row.get("symbols") is not None
    )
    source_eval_rows = [
        row for row in source_rows if row["split"] in ("val", "ergotts_test")
    ]
    synthetic_test_rows = [
        row for row in generated_rows
        if (
            row["split"] == "test_gen" and row["kind"] == "valid"
        ) or row["split"] == "test_fallacy_heldout"
    ]
    structure_holdouts = {
        row["structure_key"] for row in source_eval_rows + synthetic_test_rows
    }
    train_extract_rows = [
        row for row in [*source_rows, *generated_rows]
        if row.get("split") == "train"
        and extractable(row)
        and row["structure_key"] not in structure_holdouts
    ]
    eval_split_names = {"test_gen", "test_fallacy_heldout", "ergotts_test", "val"}
    eval_extract_rows = [
        row for row in [*source_rows, *generated_rows]
        if row.get("split") in eval_split_names
        and extractable(row)
        and (
            row.get("source") == "ergotts"
            or row.get("split") != "val"
        )
    ]
    train_task_structures = {
        row["structure_key"] for row in train_extract_rows
    }
    eval_task_structures = {
        row["structure_key"] for row in eval_extract_rows
    }
    intentional_domain_overlap = {
        row["structure_key"]
        for row in eval_extract_rows
        if row.get("source") == "generated"
        and row.get("split") == "test_gen"
        and row.get("kind") == "invalid"
    }
    unexpected_task_overlap = (
        train_task_structures & eval_task_structures
    ).difference(intentional_domain_overlap)
    if unexpected_task_overlap:
        raise AssertionError(
            "Extraction/formalization structure leakage outside the domain holdout: "
            f"{len(unexpected_task_overlap)} groups."
        )
    sft_extract = [_extract_example(row) for row in train_extract_rows]
    formalize_train_rows = [
        row for row in train_extract_rows
        if not (
            row.get("source") == "ergotts"
            and row.get("raw_source_idx") in FORMALIZE_ANNOTATION_EXCLUSIONS
        )
    ]
    formalize_eval_rows = [
        row for row in eval_extract_rows
        if not (
            row.get("source") == "ergotts"
            and row.get("raw_source_idx") in FORMALIZE_ANNOTATION_EXCLUSIONS
        )
    ]
    formalize_excluded_source_ids = {
        row["id"]
        for row in [*train_extract_rows, *eval_extract_rows]
        if row.get("source") == "ergotts"
        and row.get("raw_source_idx") in FORMALIZE_ANNOTATION_EXCLUSIONS
    }
    formalize_augmentation_rows = []
    for schema_id in FORMALIZE_AUGMENTATION_SCHEMAS:
        for variant_index in range(12):
            row = _valid_record(
                200000 + schema_id * 100 + variant_index,
                "train",
                schema_id,
                rng.choice(seen_domains),
                variant_index % 3,
                seed,
                rng,
            )
            row["task_scope"] = "formalize"
            formalize_augmentation_rows.append(row)
    train_formalize = [
        _formalize_example(row) for row in formalize_train_rows
    ] + [
        _formalize_example(row) for row in formalize_augmentation_rows
    ]
    sft_extract = _deduplicate_task_examples(sft_extract, "extract")
    sft_formalize = _deduplicate_task_examples(train_formalize, "formalize")
    eval_extract = [
        _extract_example(row, row["split"]) for row in eval_extract_rows
    ]
    eval_formalize = [
        _formalize_example(row, row["split"]) for row in formalize_eval_rows
    ]
    eval_extract = _deduplicate_task_examples(eval_extract, "extract")
    eval_formalize = _deduplicate_task_examples(eval_formalize, "formalize")

    source_prove_test_rows = [
        row for row in source_rows if row["split"] == "ergotts_test"
    ]
    eval_prove_by_key = _one_per_structure(
        source_prove_test_rows + synthetic_test_rows
    )
    eval_prove_rows = sorted(
        eval_prove_by_key.values(),
        key=lambda row: (row["split"], row["structure_key"]),
    )
    eval_prove_keys = set(eval_prove_by_key)
    valid_train_rows = [
        row for row in [*source_rows, *generated_rows]
        if row.get("split") == "train" and row.get("kind") == "valid"
    ]
    invalid_train_rows = [
        row for row in generated_rows
        if row.get("split") == "train" and row.get("kind") == "invalid"
    ]
    valid_candidates = _one_per_structure(
        [row for row in valid_train_rows if row["structure_key"] not in eval_prove_keys]
    )
    invalid_candidates = _one_per_structure(
        [row for row in invalid_train_rows if row["structure_key"] not in eval_prove_keys]
    )

    schema_bases: Dict[int, Dict[str, Any]] = {}
    for row in generated_rows:
        schema_id = row.get("schema_id")
        if (
            row["split"] == "train"
            and row["kind"] == "valid"
            and schema_id in list(range(1, 21)) + list(range(25, 33))
        ):
            schema_bases.setdefault(schema_id, row)
    for schema_id in range(25, 33):
        if schema_id not in schema_bases:
            schema_bases[schema_id] = _valid_record(
                schema_id,
                "train",
                schema_id,
                rng.choice(seen_domains),
                schema_id % 3,
                seed,
                rng,
            )

    proof_augmented_rows: List[Dict[str, Any]] = []
    curated_proof_rows = []
    curated_proof_keys = set()
    for schema_id in generators.CURATED_PROOF_SCHEMA_IDS:
        spec = generators.generate_valid_proof(
            rng, {"schema_ids": [schema_id]}
        )
        premises = [lv.fmt(formula) for formula in spec.premises]
        conclusion = lv.fmt(spec.conclusion)
        structure_key = argument_group_key(premises, conclusion)
        if structure_key in eval_prove_keys:
            raise AssertionError(
                f"Curated proof schema {schema_id} overlaps proof evaluation."
            )
        record_id = hashlib.sha1(
            f"curated-proof|{schema_id}|{premises}|{conclusion}".encode("utf-8")
        ).hexdigest()
        record = {
            "id": record_id,
            "source": "generated_proof",
            "kind": "valid",
            "style": "curated_rule_template",
            "domain": "formal",
            "text": None,
            "n_noise": None,
            "symbols": {
                variable: f"proposition {variable}"
                for variable in sorted(
                    set().union(
                        *(lv.variables(formula) for formula in [*spec.premises, spec.conclusion])
                    )
                )
            },
            "premises_nl": None,
            "conclusion_nl": None,
            "premises_formal": premises,
            "conclusion_formal": conclusion,
            "proof": spec.proof,
            "claimed_proof": None,
            "countermodel": None,
            "fallacy_type": None,
            "schema_id": schema_id,
            "structure_key": structure_key,
            "split": "train",
            "task_scope": "prove",
            "parent_id": None,
            "proof_variant_index": None,
        }
        checked = lv.verify_proof(record["proof"], symbols=record["symbols"])
        if not checked.ok or checked.argument_valid is not True:
            raise AssertionError(
                f"Curated proof schema {schema_id} failed verification."
            )
        if structure_key in valid_candidates:
            raise AssertionError(
                f"Curated proof schema {schema_id} duplicates a train structure."
            )
        valid_candidates[structure_key] = record
        curated_proof_rows.append(record)
        curated_proof_keys.add(structure_key)
        proof_augmented_rows.append(record)

    for schema_id, base in sorted(schema_bases.items()):
        for variant_index in range(1, valid_variants_per_schema + 1):
            variant = _make_proof_variant(
                base,
                variant_index,
                rng.choice(seen_domains),
                seed,
                rng,
            )
            key = variant["structure_key"]
            if key in eval_prove_keys or key in valid_candidates:
                continue
            valid_candidates[key] = variant
            proof_augmented_rows.append(variant)

    fallacy_bases: Dict[str, Dict[str, Any]] = {}
    for row in invalid_train_rows:
        fallacy_bases.setdefault(row["fallacy_type"], row)
    for fallacy_type in seen_fallacies:
        if fallacy_type not in fallacy_bases:
            invalid_spec = generators.generate_invalid_from_schema(rng, fallacy_type)
            base = {
                "id": f"template-{fallacy_type}",
                "kind": "invalid",
                "fallacy_type": fallacy_type,
                "premises_formal": invalid_spec["premises_formal"],
                "conclusion_formal": invalid_spec["conclusion_formal"],
                "claimed_proof": invalid_spec["claimed_proof"],
                "proof": None,
                "structure_key": argument_group_key(
                    invalid_spec["premises_formal"],
                    invalid_spec["conclusion_formal"],
                ),
            }
            fallacy_bases[fallacy_type] = base
    for fallacy_type, base in sorted(fallacy_bases.items()):
        if fallacy_type not in seen_fallacies:
            continue
        for variant_index in range(1, invalid_variants_per_fallacy + 1):
            variant = _make_proof_variant(
                base,
                variant_index,
                rng.choice(seen_domains),
                seed,
                rng,
            )
            key = variant["structure_key"]
            if key in eval_prove_keys or key in invalid_candidates:
                continue
            invalid_candidates[key] = variant
            proof_augmented_rows.append(variant)

    valid_validation_candidates = [
        row for row in valid_candidates.values()
        if row.get("source") == "generated_proof"
        and row["structure_key"] not in curated_proof_keys
    ]
    invalid_validation_candidates = [
        row for row in invalid_candidates.values()
        if row.get("source") == "generated_proof"
    ]
    validation_per_class = min(
        target_prove_validation_per_class,
        len(valid_validation_candidates),
        len(invalid_validation_candidates),
    )
    if validation_per_class < target_prove_validation_per_class:
        raise ValueError(
            "Insufficient unique generated proof structures for balanced "
            f"validation: valid={len(valid_validation_candidates)}, "
            f"invalid={len(invalid_validation_candidates)}, "
            f"required_per_class={target_prove_validation_per_class}."
        )
    rng.shuffle(valid_validation_candidates)
    rng.shuffle(invalid_validation_candidates)
    prove_validation_rows = (
        valid_validation_candidates[:validation_per_class]
        + invalid_validation_candidates[:validation_per_class]
    )
    for row in prove_validation_rows:
        row["split"] = "val"
    validation_keys = {row["structure_key"] for row in prove_validation_rows}
    eval_prove_rows.extend(prove_validation_rows)
    eval_prove_rows.sort(key=lambda row: (row["split"], row["structure_key"]))
    eval_prove_keys.update(validation_keys)
    eval_prove = [
        _prove_example(row, row["split"]) for row in eval_prove_rows
    ]

    valid_train_candidates = [
        row for row in valid_candidates.values()
        if row["structure_key"] not in validation_keys
    ]
    invalid_train_candidates = [
        row for row in invalid_candidates.values()
        if row["structure_key"] not in validation_keys
    ]
    available_per_class = min(
        len(valid_train_candidates), len(invalid_train_candidates)
    )
    if available_per_class < 100:
        raise ValueError(
            "Insufficient unique verified proof structures after held-out groups: "
            f"valid={len(valid_train_candidates)}, "
            f"invalid={len(invalid_train_candidates)}."
        )
    prove_count = min(target_prove_examples_per_class, available_per_class)
    if len(curated_proof_rows) > prove_count:
        raise ValueError(
            "The target prove class size is smaller than the required curated "
            f"proof examples: target={prove_count}, curated={len(curated_proof_rows)}."
        )
    remaining_valid_rows = [
        row for row in valid_train_candidates
        if row["structure_key"] not in curated_proof_keys
    ]
    valid_rows = list(curated_proof_rows)
    rng.shuffle(remaining_valid_rows)
    valid_rows.extend(
        remaining_valid_rows[:prove_count - len(curated_proof_rows)]
    )
    invalid_rows = invalid_train_candidates
    rng.shuffle(invalid_rows)
    prove_train_rows = valid_rows[:prove_count] + invalid_rows[:prove_count]
    rng.shuffle(prove_train_rows)
    selected_proof_augmented = {
        row["id"] for row in prove_train_rows + prove_validation_rows
        if row.get("source") == "generated_proof"
    }
    proof_augmented_rows = [
        row for row in proof_augmented_rows
        if row["id"] in selected_proof_augmented
    ]
    sft_prove = _deduplicate_task_examples(
        [_prove_example(row) for row in prove_train_rows],
        "prove",
    )
    required_curated_ids = {row["id"] for row in curated_proof_rows}
    if not required_curated_ids.issubset({row["id"] for row in sft_prove}):
        raise AssertionError("A required curated proof example was not exported.")

    train_prove_keys = {row["structure_key"] for row in prove_train_rows}
    if train_prove_keys & eval_prove_keys:
        raise AssertionError("Proof training structures overlap proof evaluation.")
    if len(train_prove_keys) != len(prove_train_rows):
        raise AssertionError("Proof training contains duplicate structures.")
    if len({row["structure_key"] for row in eval_prove_rows}) != len(eval_prove_rows):
        raise AssertionError("Proof evaluation contains duplicate structures.")

    eval_prove = _deduplicate_task_examples(eval_prove, "prove")
    all_records = records + formalize_augmentation_rows + proof_augmented_rows
    if len({row["id"] for row in all_records}) != len(all_records):
        raise AssertionError("Duplicate record IDs after proof augmentation.")
    training_ids = {
        row["id"] for row in sft_extract + sft_formalize + sft_prove
    }
    evaluation_ids = {
        row["id"] for row in eval_extract + eval_formalize + eval_prove
    }
    if training_ids & evaluation_ids:
        raise AssertionError("A record ID is shared by modular train and evaluation.")
    if any(row["split"] != "train" for row in sft_extract + sft_formalize + sft_prove):
        raise AssertionError("A modular training export contains a non-train record.")

    proof_labels = Counter(
        json.loads(row["messages"][1]["content"])["valid"]
        for row in sft_prove
    )
    if proof_labels[True] != proof_labels[False] or proof_labels[True] != prove_count:
        raise AssertionError("The prove training export is not class balanced.")
    proof_validation_labels = Counter(
        json.loads(row["messages"][1]["content"])["valid"]
        for row in eval_prove
        if row["split"] == "val"
    )
    if (
        proof_validation_labels[True] != validation_per_class
        or proof_validation_labels[False] != validation_per_class
    ):
        raise AssertionError(
            "The prove validation export is not balanced across both classes."
        )
    proof_length_counts = Counter(
        len((row.get("proof") or "").splitlines())
        for row in prove_train_rows if row["kind"] == "valid"
    )
    if not any(length >= 5 for length in proof_length_counts):
        raise AssertionError("The prove training export has no multi-step proofs.")

    counts = {
        "raw_source": source_diagnostics,
        "records": len(all_records),
        "training": {
            "extract": len(sft_extract),
            "formalize": len(sft_formalize),
            "prove": dict(proof_labels),
            "source_counts": dict(Counter(row["source"] for row in train_extract_rows)),
            "aligned_ergotts_train": sum(
                row.get("source") == "ergotts" for row in train_extract_rows
            ),
            "heldout_structures_removed_from_extraction_and_formalization": len(
                structure_holdouts
            ),
            "unique_proof_structures": len(train_prove_keys),
            "curated_proof_schemas": {
                str(schema_id): sum(
                    row.get("schema_id") == schema_id
                    for row in prove_train_rows
                )
                for schema_id in generators.CURATED_PROOF_SCHEMA_IDS
            },
            "formalize_synthetic_negation_scope_augmentations": len(
                formalize_augmentation_rows
            ),
            "formalize_ergotts_rows_excluded": len(
                formalize_excluded_source_ids
            ),
            "multi_step_valid_proofs": sum(
                len((row.get("proof") or "").splitlines()) >= 5
                for row in prove_train_rows
                if row["kind"] == "valid"
            ),
            "invalid_fallacy_types": len({
                row.get("fallacy_type")
                for row in prove_train_rows
                if row["kind"] == "invalid"
            }),
        },
        "evaluation": {
            "extract": dict(Counter(row["split"] for row in eval_extract)),
            "formalize": dict(Counter(row["split"] for row in eval_formalize)),
            "prove": dict(Counter(row["split"] for row in eval_prove)),
            "prove_validation_labels": dict(proof_validation_labels),
            "unique_proof_structures": len(eval_prove_keys),
            "intentional_domain_holdout_structure_overlap": len(
                train_task_structures & eval_task_structures
            ),
        },
    }

    os.makedirs(output_dir, exist_ok=True)
    output_path = lambda name: os.path.join(output_dir, name)
    split_map: Dict[str, List[str]] = defaultdict(list)
    for row in all_records:
        split_map[row["split"]].append(row["id"])
    modular_splits = {
        "version": 1,
        "seed": seed,
        "diagnostics": counts,
        "train": {
            "extract": [row["id"] for row in sft_extract],
            "formalize": [row["id"] for row in sft_formalize],
            "prove": [row["id"] for row in sft_prove],
        },
        "evaluation": {
            "extract": {split: [row["id"] for row in eval_extract if row["split"] == split]
                        for split in sorted({row["split"] for row in eval_extract})},
            "formalize": {split: [row["id"] for row in eval_formalize if row["split"] == split]
                          for split in sorted({row["split"] for row in eval_formalize})},
            "prove": {split: [row["id"] for row in eval_prove if row["split"] == split]
                      for split in sorted({row["split"] for row in eval_prove})},
        },
    }
    _write_jsonl_atomic(output_path("records.jsonl"), all_records)
    splits_path = output_path("data_splits.json")
    if os.path.exists(splits_path):
        with open(splits_path, "r", encoding="utf-8") as stream:
            data_splits = json.load(stream)
    else:
        data_splits = {}
    data_splits["version"] = 3
    data_splits["seed"] = seed
    data_splits["diagnostics"] = counts
    data_splits["splits"] = {
        key: values for key, values in sorted(split_map.items())
    }
    data_splits["modular"] = modular_splits
    _write_json_atomic(splits_path, data_splits)
    _write_json_atomic(output_path("modular_data_splits.json"), modular_splits)
    for filename, rows in (
        ("sft_extract.jsonl", sft_extract),
        ("sft_formalize.jsonl", sft_formalize),
        ("sft_prove.jsonl", sft_prove),
        ("eval_extract.jsonl", eval_extract),
        ("eval_formalize.jsonl", eval_formalize),
        ("eval_prove.jsonl", eval_prove),
    ):
        _write_jsonl_atomic(output_path(filename), rows)

    card_path = output_path("data_card.md")
    if os.path.isfile(card_path):
        source_card_path = card_path
    else:
        source_card_path = os.path.join("data", "processed", "data_card.md")
    if os.path.isfile(source_card_path):
        with open(source_card_path, "r", encoding="utf-8") as stream:
            prior_card = stream.read()
    else:
        prior_card = "# Data Card: Propositional Logic Corpus\n"
    marker = "## Modular adapter datasets"
    if marker in prior_card:
        prior_card = prior_card[:prior_card.index(marker)].rstrip() + "\n"
    prior_card = prior_card.replace(
        "## Corpus counts", "## Base corpus counts before proof-only augmentation"
    )
    prior_card = prior_card.replace(
        "- The original source JSON was not present locally, so the corpus preserves the 1,244 Ergotts rows accepted by the prior gold audit; the 356 rejected rows cannot be re-audited here.",
        f"- Raw source `{os.path.basename(raw_source_path)}` was re-audited: "
        f"{source_diagnostics['accepted_rows']} records passed and "
        f"{source_diagnostics['rejected_rows']} were rejected.",
    )
    updated_card = prior_card.rstrip() + f"""

{marker}

- Raw Ergotts source: `{os.path.basename(raw_source_path)}`; {source_diagnostics['accepted_rows']} records passed the gold proof audit, {source_diagnostics['rejected_rows']} were rejected, and {source_diagnostics['annotation_aligned_rows']} accepted rows have aligned natural-language premise/conclusion labels. {source_diagnostics['annotation_mismatched_rows']} accepted rows were excluded from extraction/formalization due to a source-label count mismatch.
- Ergotts alignment is structural (premise count and symbol keys), not a semantic equivalence check. Human review of natural-language/formula pairs remains necessary before treating the corpus as final research-grade supervision.
- Four known Ergotts rows (raw indices 656–659) whose bundled natural-language outcomes do not match their formal conditional chains are retained for extraction/proof provenance but excluded from formalization supervision.
- Extraction uses canonical symbol names assigned by sorted proposition text; duplicate prompts are collapsed after normalization. Formalization is deduplicated and augmented with verified negation/double-negation and connective-scope examples.
- `test_gen` invalid examples intentionally reuse seen fallacy structures to measure domain generalization from held-out-domain text; Ergotts held-out structures, generated valid-schema holdouts, and held-out fallacies remain disjoint from training structures.
- Proof training is deduplicated by canonical argument structure, class-balanced, and includes mandatory verified templates for compound-formula Explosion, Double Negation Introduction/Elimination, and a multi-premise derivation. Proofs may use a subset of premises, but may cite no premise absent from the prompt; invalid examples carry countermodels satisfying every premise while falsifying the conclusion.
- Proof validation reserves 50 unique valid and 50 unique invalid structures, disjoint from proof training and the test sets. Proof testing uses held-out Ergotts structures, valid schemas 21–24, and held-out fallacy types; invalid `test_gen` rows are excluded because domain does not vary the formal proof input, and handwritten examples remain outside the primary proof score.
- Train counts: `{json.dumps(counts['training'], ensure_ascii=False)}`.
- Evaluation counts: `{json.dumps(counts['evaluation'], ensure_ascii=False)}`.
- Modular train files: `sft_extract.jsonl`, `sft_formalize.jsonl`, `sft_prove.jsonl`. Held-out files: `eval_extract.jsonl`, `eval_formalize.jsonl`, `eval_prove.jsonl`. Split manifest: `modular_data_splits.json`.
- End-to-end exports are unchanged and are outside this modular training preparation.
"""
    card_tmp = f"{card_path}.tmp"
    try:
        with open(card_tmp, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(updated_card)
        os.replace(card_tmp, card_path)
    except Exception:
        if os.path.exists(card_tmp):
            os.remove(card_tmp)
        raise
    return counts


def run_offline_tests() -> List[str]:
    failures = []
    for domain, atoms in cnl.ATOM_BANK.items():
        for atom in atoms:
            if not cnl.is_clean_atom(atom):
                failures.append(f"Átomo sucio en {domain}: {atom}")

    v1, v2 = ("var", "a"), ("var", "b")
    formula = ("imp", v1, v2)
    symbols = {"a": "the server is overloaded", "b": "the website runs slowly"}
    realized = cnl.realize(formula, symbols)
    if cnl.parse_cnl(realized, symbols) != formula:
        failures.append("Propiedad round-trip CNL falló")

    signatures = set()
    for schema_id in generators.VALID_SCHEMA_CATALOG:
        spec = generators._generate_from_schema(random.Random(schema_id), schema_id)
        report = lv.verify_proof(spec.proof)
        valid, _ = lv.entails(spec.premises, spec.conclusion)
        signatures.add(argument_group_key(
            [lv.fmt(item) for item in spec.premises], lv.fmt(spec.conclusion)
        ))
        if not report.ok or report.argument_valid is not True or not valid:
            failures.append(f"Esquema válido {schema_id} no pasó la verificación.")
    if len(signatures) != len(generators.VALID_SCHEMA_CATALOG):
        failures.append("Los esquemas válidos no son todos estructuralmente distintos.")

    for name in generators.FALLACY_CATALOG:
        item = generators.generate_invalid_from_schema(random.Random(42), name)
        valid, countermodel = lv.entails(item["premises"], item["conclusion"])
        if valid or countermodel is None:
            failures.append(f"Falacia {name} no tiene contraejemplo.")
            continue
        if any(not lv.evaluate(premise, countermodel) for premise in item["premises"]):
            failures.append(f"Contraejemplo de {name} no satisface todas las premisas.")
        if lv.evaluate(item["conclusion"], countermodel):
            failures.append(f"Contraejemplo de {name} no falsifica la conclusión.")

    split_audit = [
        {
            "idx": idx,
            "group_key": f"group-{idx // 2}",
            "ok": True,
            "uses_subproof": False,
            "n_lines": 2,
        }
        for idx in range(8)
    ]
    with tempfile.TemporaryDirectory() as temp_dir:
        split_path = os.path.join(temp_dir, "splits.json")
        split_result = bt.make_splits(
            split_audit,
            seed=42,
            test_frac=0.25,
            n_test=1,
            path=split_path,
        )
    train_indices = set(split_result["train_idx"])
    test_indices = set(split_result["test_idx"])
    test_groups = {
        item["group_key"] for item in split_audit if item["idx"] in test_indices
    }
    train_groups = {
        item["group_key"] for item in split_audit if item["idx"] in train_indices
    }
    if test_groups & train_groups:
        failures.append("Un grupo de estructuras aparece en train y test.")
    if train_indices | test_indices != set(range(len(split_audit))):
        failures.append("El split de prueba dejó índices sin asignar.")

    print(f"Pruebas offline de data_pipeline finalizadas. Fallos: {len(failures)}")
    return failures

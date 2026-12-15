"""Evaluate modular task outputs and chained text-to-verdict performance."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Set, TextIO, Tuple

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import data_pipeline as dp
import cnl
import logic_verifier as lv
import model_evaluation as me


PROCESSED = ROOT / "data" / "processed"
HERE = Path(__file__).resolve().parent
MAX_NEW_TOKENS_BY_TASK = {
    "extract": 512,
    "formalize": 512,
    "prove": 1024,
}
DATE_STRING = "01 Jan 2025"
BASE_MODEL_ID = "meta-llama/Meta-Llama-3.1-8B-Instruct"
ALL_CONDITIONS = (
    "adapter_zero_shot",
    "adapter_few_shot",
    "base_zero_shot",
    "base_few_shot",
)
CONDITION_SPECS = {
    "adapter_zero_shot": {"model_group": "adapter", "few_shot": False},
    "adapter_few_shot": {"model_group": "adapter", "few_shot": True},
    "base_zero_shot": {"model_group": "base", "few_shot": False},
    "base_few_shot": {"model_group": "base", "few_shot": True},
}
CODE_FILES = (
    "results/test_protocol/evaluate_pipeline.py",
    "cnl.py",
    "data_pipeline.py",
    "inference.py",
    "logic_verifier.py",
    "model_evaluation.py",
    "tools.py",
)


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_json(value: Any) -> str:
    payload = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def atomic_write_text(path: Path, content: str) -> None:
    temporary_path = path.with_name(path.name + ".tmp")
    temporary_path.write_text(
        content,
        encoding="utf-8",
        newline="\n",
    )
    temporary_path.replace(path)


def hash_files(paths: List[Path]) -> Dict[str, str]:
    result = {}
    for path in sorted(paths, key=lambda item: item.as_posix()):
        if not path.is_file():
            raise FileNotFoundError(f"Fingerprint input is missing: {path}")
        result[path.resolve().relative_to(ROOT.resolve()).as_posix()] = (
            sha256_file(path)
        )
    return result


def build_run_fingerprint(
    partition: str,
    conditions: List[str],
) -> Dict[str, Any]:
    data_paths = [
        PROCESSED / "eval_extract.jsonl",
        PROCESSED / "eval_formalize.jsonl",
        PROCESSED / "eval_prove.jsonl",
        PROCESSED / "records.jsonl",
        PROCESSED / "sft_modular_train.jsonl",
        HERE / "few_shot_manifest.json",
    ]
    if partition == "test":
        data_paths.extend(
            [
                HERE / "prove_test_seed43.jsonl",
                HERE / "prove_test_seed43_manifest.json",
            ]
        )
    data_hashes = hash_files(data_paths)

    adapter_dir = ROOT / "models" / "runs" / "M_modular"
    adapter_files = [
        path for path in adapter_dir.rglob("*") if path.is_file()
    ]
    if not adapter_files:
        raise FileNotFoundError(f"Adapter package is empty: {adapter_dir}")
    adapter_hashes = hash_files(adapter_files)

    code_hashes = hash_files([ROOT / item for item in CODE_FILES])
    shared_parameters = {
        "base_model_id": BASE_MODEL_ID,
        "do_sample": False,
        "max_new_tokens_by_task": MAX_NEW_TOKENS_BY_TASK,
        "chat_date": DATE_STRING,
        "pad_token_id": "tokenizer.eos_token_id",
    }
    condition_parameters = {
        condition: {
            **shared_parameters,
            **CONDITION_SPECS[condition],
        }
        for condition in conditions
    }
    condition_parameters_sha256 = {
        condition: sha256_json(parameters)
        for condition, parameters in condition_parameters.items()
    }
    return {
        "partition": partition,
        "conditions": conditions,
        "condition_parameters": condition_parameters,
        "condition_parameters_sha256": condition_parameters_sha256,
        "data_files": data_hashes,
        "data_sha256": sha256_json(data_hashes),
        "adapter_files": adapter_hashes,
        "adapter_sha256": sha256_json(adapter_hashes),
        "code_files": code_hashes,
        "code_sha256": sha256_json(code_hashes),
    }


def generation_id(
    condition: str,
    task: str,
    prompt_sha256: str,
    condition_parameters_sha256: str,
    fingerprint: Dict[str, Any],
) -> str:
    return sha256_json(
        {
            "condition": condition,
            "task": task,
            "prompt_sha256": prompt_sha256,
            "condition_parameters_sha256": condition_parameters_sha256,
            "adapter_sha256": fingerprint["adapter_sha256"],
            "data_sha256": fingerprint["data_sha256"],
            "code_sha256": fingerprint["code_sha256"],
        }
    )


def resume_key(
    condition: str,
    task: str,
    prompt_sha256: str,
    condition_parameters_sha256: str,
) -> Tuple[str, str, str, str]:
    return condition, task, prompt_sha256, condition_parameters_sha256


def usage_key(row: Dict[str, Any]) -> Tuple[str, str, str, str, str, str]:
    return (
        row["condition"],
        row["task"],
        row["example_id"],
        str(row.get("split")),
        row["stage"],
        row["prompt_sha256"],
    )


def prepare_run_directory(
    output_dir: Path,
    fingerprint: Dict[str, Any],
    resume: bool,
) -> Tuple[
    Dict[Tuple[str, str, str, str], Tuple[str, Dict[str, Any]]],
    Set[Tuple[str, str, str, str, str, str]],
]:
    manifest_path = output_dir / "run_manifest.json"
    raw_path = output_dir / "raw_responses.jsonl"
    current_manifest = {
        "fingerprint": fingerprint,
        "fingerprint_sha256": sha256_json(fingerprint),
    }
    if resume:
        if not output_dir.is_dir():
            raise FileNotFoundError(
                f"Cannot resume; output directory is missing: {output_dir}"
            )
        if (output_dir / "summary.json").exists():
            raise FileExistsError(
                "This output directory already has summary.json; it appears complete."
            )
        if not manifest_path.is_file():
            raise ValueError(
                "Cannot resume without run_manifest.json; use a new output directory."
            )
        stored_manifest = json.loads(
            manifest_path.read_text(encoding="utf-8")
        )
        if stored_manifest != current_manifest:
            raise ValueError(
                "Resume refused: conditions, parameters, adapter, data, or code "
                "hashes differ from the interrupted run."
            )
        if not raw_path.exists():
            raw_path.touch()
        return load_resume_state(raw_path, fingerprint)

    if output_dir.exists():
        raise FileExistsError(
            f"Refusing to overwrite an existing output directory: {output_dir}"
        )
    output_dir.mkdir(parents=True)
    atomic_write_text(
        manifest_path,
        json.dumps(current_manifest, indent=2, sort_keys=True) + "\n",
    )
    raw_path.open("x", encoding="utf-8").close()
    return {}, set()


def load_resume_state(
    raw_path: Path,
    fingerprint: Dict[str, Any],
) -> Tuple[
    Dict[Tuple[str, str, str, str], Tuple[str, Dict[str, Any]]],
    Set[Tuple[str, str, str, str, str, str]],
]:
    cached: Dict[
        Tuple[str, str, str, str],
        Tuple[str, Dict[str, Any]],
    ] = {}
    recorded_uses: Set[Tuple[str, str, str, str, str, str]] = set()
    fingerprint_hash = sha256_json(fingerprint)
    content = raw_path.read_bytes()
    lines = content.splitlines(keepends=True)
    parsed_rows = []
    valid_length = 0
    for index, line in enumerate(lines):
        try:
            row = json.loads(line.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            if index == len(lines) - 1 and not line.endswith(b"\n"):
                with raw_path.open("r+b") as handle:
                    handle.truncate(valid_length)
                break
            raise ValueError(
                f"Resume raw log is corrupt at line {index + 1}."
            ) from exc
        if not isinstance(row, dict):
            raise ValueError(
                f"Resume raw log record {index + 1} is not a JSON object."
            )
        parsed_rows.append(row)
        valid_length += len(line)
    if lines and valid_length == len(content) and not content.endswith(b"\n"):
        with raw_path.open("ab") as handle:
            handle.write(b"\n")
    for row in parsed_rows:
        condition = row.get("condition")
        task = row.get("task")
        prompt_hash = row.get("prompt_sha256")
        params_hash = row.get("condition_parameters_sha256")
        if (
            not isinstance(condition, str)
            or not isinstance(task, str)
            or task not in MAX_NEW_TOKENS_BY_TASK
            or not isinstance(prompt_hash, str)
            or len(prompt_hash) != 64
            or not isinstance(params_hash, str)
        ):
            raise ValueError("Resume raw log has invalid cache-key fields.")
        if condition not in fingerprint["conditions"]:
            raise ValueError("Resume raw log contains an unselected condition.")
        if (
            row.get("run_fingerprint_sha256") != fingerprint_hash
            or row.get("adapter_sha256") != fingerprint["adapter_sha256"]
            or row.get("data_sha256") != fingerprint["data_sha256"]
            or row.get("code_sha256") != fingerprint["code_sha256"]
            or params_hash
            != fingerprint["condition_parameters_sha256"].get(condition)
        ):
            raise ValueError(
                "Resume raw log contains a response with mismatched provenance."
            )
        expected_generation_id = generation_id(
            condition,
            task,
            prompt_hash,
            params_hash,
            fingerprint,
        )
        if row.get("generation_id") != expected_generation_id:
            raise ValueError("Resume raw log has an invalid generation ID.")
        response = row.get("response")
        if not isinstance(response, str):
            raise ValueError("Resume raw log has a non-string response.")
        if hashlib.sha256(response.encode("utf-8")).hexdigest() != row.get(
            "response_sha256"
        ):
            raise ValueError("Resume raw log response hash does not match.")
        details = {
            key: row[key]
            for key in (
                "input_tokens",
                "new_tokens",
                "max_new_tokens",
                "hit_token_limit",
            )
        }
        if details["max_new_tokens"] != MAX_NEW_TOKENS_BY_TASK[task]:
            raise ValueError(
                "Resume raw log generation limit does not match the task."
            )
        if type(row.get("cache_hit")) is not bool:
            raise ValueError("Resume raw log has no valid cache_hit flag.")
        key = resume_key(condition, task, prompt_hash, params_hash)
        cached_value = cached.get(key)
        value = (response, details)
        if cached_value is not None and cached_value != value:
            raise ValueError(
                "Resume raw log contains conflicting outputs for one prompt."
            )
        cached[key] = value
        recorded_uses.add(usage_key(row))
    return cached, recorded_uses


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


def normalize_text(value: str) -> str:
    return re.sub(r"\s+", " ", value.casefold()).strip().strip(" .?!")


def extract_exact_match(
    prediction: str,
    reference: str,
) -> Dict[str, Any]:
    predicted = parse_json_object(prediction)
    expected = parse_json_object(reference)
    if expected is None:
        return {
            "json_valid": predicted is not None,
            "exact_match": False,
            "metric": "normalized_exact_match_lower_bound",
            "passed": False,
        }
    schema_valid = (
        predicted is not None
        and isinstance(predicted.get("symbols"), dict)
        and all(
            isinstance(key, str) and isinstance(value, str)
            for key, value in predicted["symbols"].items()
        )
        and isinstance(predicted.get("premises"), list)
        and all(isinstance(item, str) for item in predicted["premises"])
        and isinstance(predicted.get("conclusion"), str)
    )
    if not schema_valid:
        return {
            "json_valid": predicted is not None,
            "schema_valid": False,
            "exact_match": False,
            "metric": "normalized_exact_match_lower_bound",
            "passed": False,
        }
    expected_valid = (
        isinstance(expected.get("symbols"), dict)
        and isinstance(expected.get("premises"), list)
        and isinstance(expected.get("conclusion"), str)
    )
    if not expected_valid:
        return {
            "json_valid": True,
            "schema_valid": True,
            "exact_match": False,
            "metric": "normalized_exact_match_lower_bound",
            "passed": False,
        }
    predicted_symbols = sorted(
        normalize_text(value) for value in predicted["symbols"].values()
    )
    expected_symbols = sorted(
        normalize_text(value) for value in expected["symbols"].values()
        if isinstance(value, str)
    )
    predicted_premises = sorted(
        normalize_text(value) for value in predicted["premises"]
    )
    expected_premises = sorted(
        normalize_text(value) for value in expected["premises"]
        if isinstance(value, str)
    )
    exact = (
        predicted_symbols == expected_symbols
        and predicted_premises == expected_premises
        and normalize_text(predicted["conclusion"])
        == normalize_text(expected["conclusion"])
    )
    return {
        "json_valid": True,
        "schema_valid": True,
        "exact_match": exact,
        "metric": "normalized_exact_match_lower_bound",
        "passed": exact,
    }


def build_formalize_prompt(extraction: Dict[str, Any]) -> str:
    symbols = extraction["symbols"]
    premises = extraction["premises"]
    conclusion = extraction["conclusion"]
    return (
        "<task>formalize</task>\nSYMBOLS:\n"
        + "\n".join(
            f"{key}: {symbols[key]}" for key in sorted(symbols)
        )
        + "\nPREMISES:\n"
        + "\n".join(
            f"{index}. {premise}"
            for index, premise in enumerate(premises, 1)
        )
        + f"\nCONCLUSION:\n{conclusion}"
    )


def build_prove_prompt(formalization: Dict[str, Any]) -> str:
    premises = formalization["premises"]
    conclusion = formalization["conclusion"]
    return (
        "<task>prove</task>\nPREMISES:\n"
        + "\n".join(
            f"{index}. {premise}"
            for index, premise in enumerate(premises, 1)
        )
        + f"\nCONCLUSION:\n{conclusion}"
    )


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


def parse_cnl_extract(value: Dict[str, Any]) -> Tuple[List[str], str]:
    if not valid_extract_payload(value):
        raise ValueError("Invalid extract payload.")
    premises = [
        lv.fmt(cnl.parse_cnl(text, value["symbols"]))
        for text in value["premises"]
    ]
    conclusion = lv.fmt(
        cnl.parse_cnl(value["conclusion"], value["symbols"])
    )
    return premises, conclusion


def extract_cnl_structure_result(
    prediction: str,
    expected_structure_key: Optional[str],
) -> Dict[str, Any]:
    predicted = parse_json_object(prediction)
    if not valid_extract_payload(predicted):
        return {
            "json_valid": predicted is not None,
            "schema_valid": False,
            "parser_compatible": False,
            "metric": "cnl_canonical_structure",
            "passed": False,
        }
    try:
        premises, conclusion = parse_cnl_extract(predicted)
        predicted_key = dp.argument_group_key(premises, conclusion)
    except cnl.CNLError as exc:
        return {
            "json_valid": True,
            "schema_valid": True,
            "parser_compatible": False,
            "metric": "cnl_canonical_structure",
            "passed": False,
            "parser_error": str(exc),
        }
    except (lv.FormulaError, ValueError) as exc:
        return {
            "json_valid": True,
            "schema_valid": True,
            "parser_compatible": True,
            "metric": "cnl_canonical_structure",
            "passed": False,
            "structure_error": str(exc),
        }
    matched = (
        expected_structure_key is not None
        and predicted_key == expected_structure_key
    )
    return {
        "json_valid": True,
        "schema_valid": True,
        "parser_compatible": True,
        "metric": "cnl_canonical_structure",
        "structural_match": matched,
        "passed": matched,
    }


def synthetic_train_cnl_preflight(
    records: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    train_rows = load_jsonl(PROCESSED / "sft_modular_train.jsonl")
    synthetic_extracts = [
        row
        for row in train_rows
        if row.get("task") == "extract"
        and records.get(row.get("id"), {}).get("source") == "generated"
    ]
    parseable = 0
    correct = 0
    errors = Counter()
    for row in synthetic_extracts:
        source = records[row["id"]]
        reference = parse_json_object(row["messages"][1]["content"])
        if reference is None:
            errors["invalid_reference_json"] += 1
            continue
        try:
            premises, conclusion = parse_cnl_extract(reference)
            parseable += 1
            if dp.argument_group_key(premises, conclusion) == source.get(
                "structure_key"
            ):
                correct += 1
        except cnl.CNLError as exc:
            errors[str(exc).split(":")[0]] += 1
        except (lv.FormulaError, ValueError) as exc:
            errors[type(exc).__name__] += 1
    total = len(synthetic_extracts)
    return {
        "scope": "synthetic extract references in train only",
        "examples": total,
        "parser_accepted": parseable,
        "canonical_structure_matches": correct,
        "passed": total > 0 and parseable == total and correct == total,
        "errors": dict(sorted(errors.items())),
    }


def synthetic_test_cnl_format_preflight(
    extract_rows: List[Dict[str, Any]],
) -> Dict[str, Any]:
    target_splits = {"test_gen", "test_fallacy_heldout"}
    counts: Dict[str, Dict[str, Any]] = {
        split: {"examples": 0, "parser_accepted": 0, "errors": []}
        for split in sorted(target_splits)
    }
    for row in extract_rows:
        split = row.get("split")
        if split not in target_splits:
            continue
        result = counts[split]
        result["examples"] += 1
        reference = parse_json_object(row["messages"][1]["content"])
        try:
            if reference is None:
                raise ValueError("Invalid reference JSON.")
            parse_cnl_extract(reference)
            result["parser_accepted"] += 1
        except (cnl.CNLError, lv.FormulaError, ValueError) as exc:
            result["errors"].append(
                {
                    "example_id": hashlib.sha256(
                        row["id"].encode("utf-8")
                    ).hexdigest()[:16],
                    "error": type(exc).__name__,
                }
            )
    failed = {
        split: result
        for split, result in counts.items()
        if result["examples"] == 0
        or result["parser_accepted"] != result["examples"]
    }
    if failed:
        raise ValueError(
            "CNL reference-format preflight failed for synthetic test splits: "
            + json.dumps(failed, sort_keys=True)
        )
    return counts


def valid_formalization_payload(value: Any) -> bool:
    if (
        not isinstance(value, dict)
        or not isinstance(value.get("premises"), list)
        or not value["premises"]
        or any(not isinstance(item, str) for item in value["premises"])
        or not isinstance(value.get("conclusion"), str)
    ):
        return False
    try:
        for formula in [*value["premises"], value["conclusion"]]:
            lv.parse_formula(formula)
    except lv.FormulaError:
        return False
    return True


def formalization_structure_result(
    prediction: str,
    reference: Dict[str, Any],
) -> Dict[str, Any]:
    predicted = parse_json_object(prediction)
    if not valid_formalization_payload(predicted):
        return {
            "applicable": True,
            "verified": False,
            "status": "invalid_formalization",
        }
    try:
        predicted_key = dp.argument_group_key(
            predicted["premises"], predicted["conclusion"]
        )
        reference_key = dp.argument_group_key(
            reference["premises"], reference["conclusion"]
        )
    except (lv.FormulaError, ValueError) as exc:
        return {
            "applicable": True,
            "verified": False,
            "status": "invalid_formula",
            "reason": str(exc),
        }
    verified = predicted_key == reference_key
    return {
        "applicable": True,
        "verified": verified,
        "status": (
            "verified_canonical_structure"
            if verified
            else "canonical_structure_mismatch"
        ),
    }


def formula_complexity(premises: List[str], conclusion: str) -> Dict[str, Any]:
    nodes = [
        lv.parse_formula(formula)
        for formula in [*premises, conclusion]
    ]

    def count_nodes(node: Tuple[Any, ...]) -> int:
        if node[0] in {"var", "bot"}:
            return 1
        return 1 + sum(
            count_nodes(child)
            for child in node[1:]
            if isinstance(child, tuple)
        )

    variable_count = len(
        set().union(*(set(lv.variables(node)) for node in nodes))
    )
    node_count = sum(count_nodes(node) for node in nodes)
    if variable_count <= 3 and node_count <= 8:
        bucket = "simple"
    elif variable_count <= 5 and node_count <= 15:
        bucket = "medium"
    else:
        bucket = "complex"
    return {
        "bucket": bucket,
        "variables": variable_count,
        "premises": len(premises),
        "formula_nodes": node_count,
    }


def load_split_rows(task: str, partition: str) -> List[Dict[str, Any]]:
    rows = load_jsonl(PROCESSED / f"eval_{task}.jsonl")
    if partition == "validation":
        return [row for row in rows if row.get("split") == "val"]
    return [
        row
        for row in rows
        if row.get("split") not in {"train", "val"}
    ]


def load_new_prove_rows(partition: str) -> List[Dict[str, Any]]:
    if partition != "test":
        return []
    path = HERE / "prove_test_seed43.jsonl"
    if not path.is_file():
        raise FileNotFoundError(
            "The generated prove test is missing; run generate_prove_test.py first."
        )
    return load_jsonl(path)


def rows_for_partition(partition: str) -> Dict[str, List[Dict[str, Any]]]:
    task_rows = {
        task: load_split_rows(task, partition)
        for task in ("extract", "formalize", "prove")
    }
    task_rows["prove"].extend(load_new_prove_rows(partition))
    return task_rows


def source_index() -> Dict[str, Dict[str, Any]]:
    rows = load_jsonl(PROCESSED / "records.jsonl")
    return {row["id"]: row for row in rows}


def fixed_few_shot_rows() -> Dict[str, List[Dict[str, Any]]]:
    manifest_path = HERE / "few_shot_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    train_rows = load_jsonl(PROCESSED / "sft_modular_train.jsonl")
    indexed = {
        (row["task"], row["id"]): row
        for row in train_rows
    }
    result = {}
    for task, ids in manifest["ids_by_task"].items():
        selected = []
        for example_id in ids:
            row = indexed.get((task, example_id))
            if row is None:
                raise ValueError(
                    f"Few-shot ID is not in the task's train export: {task}/{example_id}"
                )
            selected.append(row)
        result[task] = selected
    return result


def few_shot_prompt(
    task: str,
    prompt: str,
    examples: Dict[str, List[Dict[str, Any]]],
) -> str:
    blocks = [
        "Use these fixed training examples as demonstrations. "
        "Now solve the final input.",
    ]
    for index, example in enumerate(examples[task], 1):
        blocks.extend(
            [
                f"Training example {index} input:",
                example["messages"][0]["content"],
                f"Training example {index} output:",
                example["messages"][1]["content"],
            ]
        )
    blocks.extend(["New input:", prompt])
    return "\n\n".join(blocks)


def generation_prompt(tokenizer: Any, content: str) -> Any:
    messages = [{"role": "user", "content": content}]
    try:
        return tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            date_string=DATE_STRING,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
        )


def generate(
    model: Any,
    tokenizer: Any,
    prompt: str,
    task: str,
) -> Tuple[str, Dict[str, Any]]:
    import torch

    max_new_tokens = MAX_NEW_TOKENS_BY_TASK[task]
    input_ids = generation_prompt(tokenizer, prompt)
    if hasattr(input_ids, "input_ids"):
        input_ids = input_ids.input_ids
    if isinstance(input_ids, list) and input_ids and isinstance(input_ids[0], list):
        input_ids = input_ids[0]
    if not hasattr(input_ids, "shape"):
        input_ids = torch.tensor([list(input_ids)], dtype=torch.long)
    elif len(input_ids.shape) == 1:
        input_ids = input_ids.unsqueeze(0)
    elif len(input_ids.shape) != 2:
        raise ValueError("Chat template returned input IDs with an unsupported shape.")
    inputs = {"input_ids": input_ids.to(model.device)}
    attention_mask = torch.ones_like(inputs["input_ids"])
    inputs["attention_mask"] = attention_mask
    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    input_length = inputs["input_ids"].shape[1]
    new_tokens = output[0][input_length:]
    decoded = tokenizer.decode(new_tokens, skip_special_tokens=True)
    eos_ids = tokenizer.eos_token_id
    if isinstance(eos_ids, int):
        eos_ids = {eos_ids}
    else:
        eos_ids = set(eos_ids or [])
    token_ids = new_tokens.tolist()
    hit_limit = (
        len(token_ids) == max_new_tokens
        and (not token_ids or token_ids[-1] not in eos_ids)
    )
    return decoded, {
        "input_tokens": int(input_length),
        "new_tokens": len(token_ids),
        "max_new_tokens": max_new_tokens,
        "hit_token_limit": hit_limit,
    }


def task_reference_result(
    task: str,
    prompt: str,
    expected: str,
    prediction: str,
    split: Optional[str] = None,
    source: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    if task == "extract":
        if split in {"test_gen", "test_fallacy_heldout"}:
            source = source or {}
            return extract_cnl_structure_result(
                prediction,
                source.get("structure_key"),
            )
        return extract_exact_match(prediction, expected)
    return me.verify_generated_response(task, prompt, expected, prediction)


def class_metrics(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    labels = [row["gold_valid"] for row in rows]
    predictions = [row["predicted_valid"] for row in rows]
    paired = list(zip(labels, predictions))
    counts = Counter(labels)
    result: Dict[str, Any] = {
        "n": len(rows),
        "evaluable": sum(predicted is not None for predicted in predictions),
        "unanswered": sum(predicted is None for predicted in predictions),
        "class_counts": {
            "valid": counts[True],
            "invalid": counts[False],
        },
    }
    for label, name in ((True, "valid"), (False, "invalid")):
        support = sum(value is label for value in labels)
        true_positive = sum(
            gold is label and predicted is label
            for gold, predicted in paired
        )
        if support:
            result[f"recall_{name}"] = true_positive / support
    if counts[True] and counts[False]:
        result["balanced_accuracy"] = (
            result["recall_valid"] + result["recall_invalid"]
        ) / 2
        f1_values = []
        for label, name in ((True, "valid"), (False, "invalid")):
            tp = sum(
                gold is label and predicted is label
                for gold, predicted in paired
            )
            fp = sum(
                gold is not label and predicted is label
                for gold, predicted in paired
                if predicted is not None
            )
            precision = tp / (tp + fp) if tp + fp else 0.0
            recall = result[f"recall_{name}"] or 0.0
            f1_values.append(
                2 * precision * recall / (precision + recall)
                if precision + recall
                else 0.0
            )
            result[f"precision_{name}"] = precision
        result["macro_f1"] = sum(f1_values) / 2
        result["confusion_matrix"] = {
            "gold_valid_pred_valid": sum(
                gold and predicted is True for gold, predicted in paired
            ),
            "gold_valid_pred_invalid": sum(
                gold and predicted is False for gold, predicted in paired
            ),
            "gold_invalid_pred_valid": sum(
                not gold and predicted is True for gold, predicted in paired
            ),
            "gold_invalid_pred_invalid": sum(
                not gold and predicted is False for gold, predicted in paired
            ),
            "unanswered": sum(predicted is None for predicted in predictions),
        }
    return result


def grouped_prove_metrics(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    groups: Dict[str, Dict[str, List[bool]]] = {
        "schema_or_fallacy": defaultdict(list),
        "complexity": defaultdict(list),
        "heldout_status": defaultdict(list),
        "heldout_fallacy": defaultdict(list),
    }
    for row in rows:
        passed = bool(row.get("verified"))
        groups["schema_or_fallacy"][row.get("_schema_or_fallacy", "unknown")].append(
            passed
        )
        groups["complexity"][row.get("_complexity", "unknown")].append(passed)
        groups["heldout_status"][row.get("_heldout_status", "not_applicable")].append(
            passed
        )
        heldout_fallacy = row.get("_heldout_fallacy")
        if heldout_fallacy:
            groups["heldout_fallacy"][heldout_fallacy].append(passed)
    return {
        name: {
            group: {
                "n": len(values),
                "verified": sum(values),
                "rate": sum(values) / len(values),
            }
            for group, values in sorted(grouped.items())
        }
        for name, grouped in groups.items()
    }


def aggregate_condition(
    task_results: Dict[str, List[Dict[str, Any]]],
    e2e_results: List[Dict[str, Any]],
    truncations: List[Dict[str, Any]],
) -> Dict[str, Any]:
    task_summary = {}
    for task, rows in task_results.items():
        if task == "extract":
            by_split: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
            for row in rows:
                by_split[str(row.get("_split", "unknown"))].append(row)
            task_summary[task] = {
                "n": len(rows),
                "by_split": {
                    split: {
                        "metric": split_rows[0].get(
                            "metric", "not_applicable"
                        ),
                        "n": len(split_rows),
                        "format_valid": sum(
                            bool(row.get("schema_valid")) for row in split_rows
                        ),
                        "parser_accepted": (
                            sum(bool(row.get("parser_compatible")) for row in split_rows)
                            if split_rows[0].get("metric")
                            == "cnl_canonical_structure"
                            else None
                        ),
                        "passed": sum(
                            bool(row.get("passed")) for row in split_rows
                        ),
                    }
                    for split, split_rows in sorted(by_split.items())
                },
            }
        else:
            task_summary[task] = {
                "n": len(rows),
                "passed": sum(bool(row.get("verified")) for row in rows),
            }
        if task == "prove":
            task_summary[task]["breakdowns"] = grouped_prove_metrics(rows)

    grouped: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for row in e2e_results:
        grouped[(row["split"], row["source"])].append(row)
    e2e_summary = {}
    for (split, source), rows in sorted(grouped.items()):
        e2e_summary[f"{split}|{source}"] = class_metrics(rows)
        e2e_summary[f"{split}|{source}"]["strict_pipeline_success"] = sum(
            bool(row["strict_success"]) for row in rows
        )
        logical_success_count = sum(
            bool(row["logical_success"]) for row in rows
        )
        e2e_summary[f"{split}|{source}"]["logical_pipeline_success"] = (
            logical_success_count
        )
        e2e_summary[f"{split}|{source}"]["logical_pipeline_success_rate"] = (
            logical_success_count / len(rows) if rows else 0.0
        )

    truncations_by_task = Counter(
        item["task"]
        for item in truncations
        if item["hit_token_limit"]
    )
    return {
        "task_metrics": task_summary,
        "end_to_end_by_split_and_source": e2e_summary,
        "generation_calls": sum(
            not bool(item.get("cache_hit")) for item in truncations
        ),
        "unique_prompts": len(truncations),
        "cached_responses_reused": sum(
            bool(item.get("cache_hit")) for item in truncations
        ),
        "truncated_responses": sum(
            bool(item["hit_token_limit"]) for item in truncations
        ),
        "truncated_responses_by_task": dict(sorted(truncations_by_task.items())),
        "token_limits_by_task": MAX_NEW_TOKENS_BY_TASK,
    }


def run_condition(
    condition: str,
    model: Any,
    tokenizer: Any,
    use_few_shot: bool,
    task_rows: Dict[str, List[Dict[str, Any]]],
    records: Dict[str, Dict[str, Any]],
    fewshot_examples: Dict[str, List[Dict[str, Any]]],
    raw_writer: TextIO,
    fingerprint: Dict[str, Any],
    resume_cache: Dict[
        Tuple[str, str, str, str],
        Tuple[str, Dict[str, Any]],
    ],
    recorded_uses: Set[Tuple[str, str, str, str, str, str]],
) -> Tuple[
    Dict[str, List[Dict[str, Any]]],
    List[Dict[str, Any]],
    List[Dict[str, Any]],
    List[Dict[str, Any]],
]:
    cache: Dict[Tuple[str, str], Tuple[str, Dict[str, Any]]] = {}
    truncations: List[Dict[str, Any]] = []

    def infer(
        task: str,
        raw_prompt: str,
        example_id: str,
        split: Optional[str],
        stage: str,
    ) -> Tuple[str, Dict[str, Any]]:
        final_prompt = (
            few_shot_prompt(task, raw_prompt, fewshot_examples)
            if use_few_shot
            else raw_prompt
        )
        cache_key = (task, final_prompt)
        prompt_hash = hashlib.sha256(
            final_prompt.encode("utf-8")
        ).hexdigest()
        params_hash = fingerprint["condition_parameters_sha256"][condition]
        saved_key = resume_key(condition, task, prompt_hash, params_hash)
        cache_hit = True
        if cache_key not in cache:
            saved_response = resume_cache.get(saved_key)
            if saved_response is not None:
                response, details = saved_response
            else:
                response, details = generate(
                    model, tokenizer, final_prompt, task
                )
                cache_hit = False
            cache[cache_key] = (response, details)
            truncations.append(
                {
                    "task": task,
                    "hit_token_limit": details["hit_token_limit"],
                    "cache_hit": cache_hit,
                }
            )
        response, details = cache[cache_key]
        example_hash = hashlib.sha256(
            example_id.encode("utf-8")
        ).hexdigest()[:16]
        raw_row = {
            "condition": condition,
            "task": task,
            "split": split,
            "stage": stage,
            "example_id": example_hash,
            "prompt_sha256": prompt_hash,
            "condition_parameters_sha256": params_hash,
            "adapter_sha256": fingerprint["adapter_sha256"],
            "data_sha256": fingerprint["data_sha256"],
            "code_sha256": fingerprint["code_sha256"],
            "run_fingerprint_sha256": sha256_json(fingerprint),
            "generation_id": generation_id(
                condition,
                task,
                prompt_hash,
                params_hash,
                fingerprint,
            ),
            "response": response,
            "response_sha256": hashlib.sha256(
                response.encode("utf-8")
            ).hexdigest(),
            "cache_hit": cache_hit,
            **details,
        }
        current_use = usage_key(raw_row)
        if current_use not in recorded_uses:
            raw_writer.write(
                json.dumps(raw_row, ensure_ascii=False, sort_keys=True) + "\n"
            )
            raw_writer.flush()
            recorded_uses.add(current_use)
        return response, details

    task_results: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    task_predictions = []
    for task in ("extract", "formalize", "prove"):
        for example in task_rows[task]:
            prompt = example["messages"][0]["content"]
            expected = example["messages"][1]["content"]
            prediction, details = infer(
                task,
                prompt,
                example["id"],
                example.get("split"),
                "task_eval",
            )
            source = records.get(example["id"], {})
            checked = task_reference_result(
                task,
                prompt,
                expected,
                prediction,
                split=example.get("split"),
                source=source,
            )
            checked["_split"] = example.get("split")
            if task == "prove":
                schema_id = example.get("schema_id", source.get("schema_id"))
                fallacy_type = example.get(
                    "fallacy_type", source.get("fallacy_type")
                )
                if schema_id is not None:
                    checked["_schema_or_fallacy"] = f"schema_{schema_id}"
                elif fallacy_type:
                    checked["_schema_or_fallacy"] = str(fallacy_type)
                else:
                    checked["_schema_or_fallacy"] = "unknown"
                complexity = example.get("complexity")
                if not complexity and source.get("premises_formal"):
                    complexity = formula_complexity(
                        source["premises_formal"],
                        source["conclusion_formal"],
                    )
                checked["_complexity"] = (
                    complexity.get("bucket", "unknown")
                    if isinstance(complexity, dict)
                    else "unknown"
                )
                checked["_heldout_status"] = (
                    "heldout"
                    if example.get("heldout_fallacy")
                    or example.get("split") == "test_fallacy_heldout"
                    else "seen_or_not_applicable"
                )
                checked["_heldout_fallacy"] = (
                    fallacy_type
                    if checked["_heldout_status"] == "heldout"
                    else None
                )
            task_results[task].append(checked)
            task_predictions.append(
                {
                    "condition": condition,
                    "task": task,
                    "split": example.get("split"),
                    "example_id": hashlib.sha256(
                        example["id"].encode("utf-8")
                    ).hexdigest()[:16],
                    "prediction_sha256": hashlib.sha256(
                        prediction.encode("utf-8")
                    ).hexdigest(),
                    "reference_check": checked,
                    **details,
                }
            )

    e2e_results = []
    for example in task_rows["extract"]:
        record = records.get(example["id"])
        if record is None:
            raise ValueError(f"No source record for E2E row {example['id']}.")
        original_prompt = example["messages"][0]["content"]
        extract_prediction, extract_tokens = infer(
            "extract",
            original_prompt,
            example["id"],
            example.get("split"),
            "e2e_extract",
        )
        extract_check = task_reference_result(
            "extract",
            original_prompt,
            example["messages"][1]["content"],
            extract_prediction,
            split=example.get("split"),
            source=record,
        )
        extracted = parse_json_object(extract_prediction)
        stage_status = {
            "extract_valid": valid_extract_payload(extracted),
            "formalize_valid": False,
            "prove_verified": False,
        }
        formalization_prediction = None
        proof_prediction = None
        formalize_tokens = None
        prove_tokens = None
        formalize_check: Dict[str, Any] = {
            "verified": False,
            "status": "not_run_after_extract_failure",
        }
        prove_check: Dict[str, Any] = {
            "verified": False,
            "status": "not_run_after_formalize_failure",
        }
        predicted_valid = None

        if stage_status["extract_valid"]:
            formalize_prompt = build_formalize_prompt(extracted)
            formalization_prediction, formalize_tokens = infer(
                "formalize",
                formalize_prompt,
                example["id"],
                example.get("split"),
                "e2e_formalize",
            )
            formalized = parse_json_object(formalization_prediction)
            stage_status["formalize_valid"] = valid_formalization_payload(
                formalized
            )
            gold_formalization = {
                "premises": record["premises_formal"],
                "conclusion": record["conclusion_formal"],
            }
            formalize_check = formalization_structure_result(
                formalization_prediction,
                gold_formalization,
            )
            if stage_status["formalize_valid"]:
                prove_prompt = build_prove_prompt(formalized)
                proof_prediction, prove_tokens = infer(
                    "prove",
                    prove_prompt,
                    example["id"],
                    example.get("split"),
                    "e2e_prove",
                )
                prove_check = me.verify_generated_response(
                    "prove", prove_prompt, "", proof_prediction
                )
                stage_status["prove_verified"] = bool(
                    prove_check.get("verified")
                )
                proof_object = parse_json_object(proof_prediction)
                claim = proof_object.get("valid") if proof_object else None
                if type(claim) is bool:
                    predicted_valid = claim

        gold_valid = record.get("kind") == "valid"
        verdict_correct = (
            predicted_valid is not None and predicted_valid is gold_valid
        )
        logical_success = (
            bool(formalize_check.get("verified"))
            and bool(prove_check.get("verified"))
            and verdict_correct
        )
        strict_success = (
            extract_check.get("passed", False) and logical_success
        )
        complexity = (
            formula_complexity(
                record["premises_formal"], record["conclusion_formal"]
            )
            if record.get("premises_formal") and record.get("conclusion_formal")
            else {"bucket": "unknown"}
        )
        e2e_results.append(
            {
                "condition": condition,
                "example_id": hashlib.sha256(
                    example["id"].encode("utf-8")
                ).hexdigest()[:16],
                "split": example.get("split"),
                "source": record.get("source", "unknown"),
                "gold_valid": gold_valid,
                "predicted_valid": predicted_valid,
                "verdict_correct": verdict_correct,
                "logical_success": logical_success,
                "strict_success": strict_success,
                "complexity": complexity,
                "schema_id": record.get("schema_id"),
                "fallacy_type": record.get("fallacy_type"),
                "extract_check": extract_check,
                "formalize_check": formalize_check,
                "prove_check": prove_check,
                "stage_status": stage_status,
                "tokens": {
                    "extract": extract_tokens,
                    "formalize": formalize_tokens,
                    "prove": prove_tokens,
                },
            }
        )

    return task_results, e2e_results, task_predictions + [
        {
            "condition": condition,
            "end_to_end": row,
        }
        for row in e2e_results
    ], truncations


def dry_run_summary(
    partition: str,
    task_rows: Dict[str, List[Dict[str, Any]]],
    records: Dict[str, Dict[str, Any]],
    cnl_preflight: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    e2e_rows = task_rows["extract"]
    sources: Dict[Tuple[str, str, str], int] = Counter()
    for row in e2e_rows:
        record = records.get(row["id"])
        if record is None:
            raise ValueError(f"No source record for E2E row {row['id']}.")
        sources[
            (
                str(row.get("split")),
                str(record.get("source")),
                str(record.get("kind")),
            )
        ] += 1
    return {
        "partition": partition,
        "inference_executed": False,
        "rows_by_task": {
            task: len(rows) for task, rows in task_rows.items()
        },
        "end_to_end_rows": len(e2e_rows),
        "end_to_end_by_split_source_class": {
            "|".join(key): value for key, value in sorted(sources.items())
        },
        "new_prove_test_rows_loaded": len(
            [
                row
                for row in task_rows["prove"]
                if row.get("source") == "generated_proof_seed43"
            ]
        ),
        "max_new_tokens_by_task": MAX_NEW_TOKENS_BY_TASK,
        "truncated_responses": "not determined; no inference executed",
        "cnl_preflight": cnl_preflight,
    }


def run_models(
    partition: str,
    output_dir: Path,
    task_rows: Dict[str, List[Dict[str, Any]]],
    records: Dict[str, Dict[str, Any]],
    conditions: List[str],
    fingerprint: Dict[str, Any],
    resume_cache: Dict[
        Tuple[str, str, str, str],
        Tuple[str, Dict[str, Any]],
    ],
    recorded_uses: Set[Tuple[str, str, str, str, str, str]],
    cnl_preflight: Optional[Dict[str, Any]] = None,
) -> None:
    import torch
    import inference

    fewshot_examples = fixed_few_shot_rows()
    all_predictions = []
    all_summaries = {}
    raw_writer = (output_dir / "raw_responses.jsonl").open(
        "a", encoding="utf-8"
    )
    try:
        for model_group in ("base", "adapter"):
            group_conditions = [
                condition
                for condition in conditions
                if CONDITION_SPECS[condition]["model_group"] == model_group
            ]
            if not group_conditions:
                continue
            if model_group == "base":
                model, tokenizer = inference.load_base_model()
            else:
                model, tokenizer = inference.load_trained_model()
            for condition in group_conditions:
                few_shot = CONDITION_SPECS[condition]["few_shot"]
                task_results, e2e_results, predictions, truncations = run_condition(
                    condition,
                    model,
                    tokenizer,
                    few_shot,
                    task_rows,
                    records,
                    fewshot_examples,
                    raw_writer,
                    fingerprint,
                    resume_cache,
                    recorded_uses,
                )
                all_predictions.extend(predictions)
                all_summaries[condition] = aggregate_condition(
                    task_results, e2e_results, truncations
                )
            del model
            del tokenizer
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    finally:
        raw_writer.close()

    generated_ids_by_condition: Dict[str, Set[str]] = defaultdict(set)
    for row in load_jsonl(output_dir / "raw_responses.jsonl"):
        if not row["cache_hit"]:
            generated_ids_by_condition[row["condition"]].add(
                row["generation_id"]
            )
    for condition, summary in all_summaries.items():
        summary["generation_calls_total"] = len(
            generated_ids_by_condition[condition]
        )

    prediction_content = "".join(
        json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
        for row in all_predictions
    )
    atomic_write_text(output_dir / "predictions.jsonl", prediction_content)
    summary = {
        "partition": partition,
        "models": all_summaries,
        "generation": {
            "do_sample": False,
            "max_new_tokens_by_task": MAX_NEW_TOKENS_BY_TASK,
            "chat_date": DATE_STRING,
            "conditions": conditions,
        },
        "run_fingerprint": fingerprint,
        "logical_pipeline_success_definition": (
            "formalize_check.verified AND prove_check.verified "
            "AND verdict_correct; exact extract match is not required."
        ),
        "cnl_preflight": cnl_preflight,
    }
    atomic_write_text(
        output_dir / "summary.json",
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--partition",
        choices=("validation", "test"),
        default="validation",
    )
    parser.add_argument("--allow-test-inference", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--conditions",
        nargs="+",
        choices=ALL_CONDITIONS,
        default=list(ALL_CONDITIONS),
        help="Conditions to evaluate; defaults to all four.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from compatible raw responses in the existing output directory.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=HERE / "validation_run",
    )
    args = parser.parse_args()
    if len(set(args.conditions)) != len(args.conditions):
        parser.error("--conditions must not contain duplicates.")
    if args.resume and args.dry_run:
        parser.error("--resume cannot be combined with --dry-run.")
    if args.partition == "test" and not args.dry_run and not args.allow_test_inference:
        parser.error(
            "Test inference is gated; pass --allow-test-inference only after "
            "the test protocol is approved and frozen."
        )
    if args.partition == "validation" and args.allow_test_inference:
        parser.error("--allow-test-inference is only valid with --partition test.")
    args.output_dir = args.output_dir.resolve()
    try:
        args.output_dir.relative_to(HERE.resolve())
    except ValueError:
        parser.error("--output-dir must be inside results/test_protocol/.")
    if not args.resume and args.output_dir.exists():
        raise FileExistsError(
            f"Refusing to overwrite an existing output directory: {args.output_dir}"
        )
    if args.dry_run and not args.output_dir.exists():
        args.output_dir.mkdir(parents=True)

    task_rows = rows_for_partition(args.partition)
    records = source_index()
    if args.partition == "validation":
        if any(row.get("split") != "val" for rows in task_rows.values() for row in rows):
            raise AssertionError("Validation mode selected a non-validation row.")
    else:
        if any(
            row.get("split") in {"train", "val"}
            for rows in task_rows.values()
            for row in rows
        ):
            raise AssertionError("Test mode selected a train/validation row.")

    cnl_preflight = None
    if args.partition == "test":
        train_preflight = synthetic_train_cnl_preflight(records)
        if not train_preflight["passed"]:
            raise RuntimeError(
                "Synthetic train CNL reference preflight failed: "
                + json.dumps(train_preflight, sort_keys=True)
            )
        test_format_preflight = synthetic_test_cnl_format_preflight(
            task_rows["extract"]
        )
        cnl_preflight = {
            "synthetic_train_references": train_preflight,
            "synthetic_test_reference_format": test_format_preflight,
        }

    if args.dry_run:
        summary = dry_run_summary(
            args.partition,
            task_rows,
            records,
            cnl_preflight,
        )
        (args.output_dir / "preflight_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
        return

    fingerprint = build_run_fingerprint(args.partition, args.conditions)
    resume_cache, recorded_uses = prepare_run_directory(
        args.output_dir,
        fingerprint,
        args.resume,
    )
    run_models(
        args.partition,
        args.output_dir,
        task_rows,
        records,
        args.conditions,
        fingerprint,
        resume_cache,
        recorded_uses,
        cnl_preflight,
    )


if __name__ == "__main__":
    main()

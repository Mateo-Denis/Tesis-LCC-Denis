"""Shared verification helpers for evaluating modular model generations."""

import json
import re

import logic_verifier as lv


def _parse_json_object(text):
    if not isinstance(text, str):
        return None
    start = text.find("{")
    if start < 0:
        return None
    try:
        payload, _ = json.JSONDecoder().raw_decode(text[start:])
    except json.JSONDecodeError:
        return None
    return payload if isinstance(payload, dict) else None


def _parse_prove_prompt(prompt):
    match = re.search(
        r"PREMISES:\s*\n(.*?)\nCONCLUSION:\s*\n(.+?)\s*$",
        prompt,
        flags=re.DOTALL,
    )
    if match is None:
        return None

    premises = []
    for line in match.group(1).splitlines():
        item = re.match(r"\s*\d+\.\s*(.+?)\s*$", line)
        if item is None:
            return None
        premises.append(item.group(1))
    if not premises:
        return None
    return premises, match.group(2).strip()


def _normalize_argument(premises, conclusion):
    if (
        not isinstance(premises, list)
        or not premises
        or any(not isinstance(item, str) for item in premises)
        or not isinstance(conclusion, str)
    ):
        raise ValueError("Se esperaba una lista de premisas y una conclusion textual.")
    normalized_premises = [lv.fmt(lv.parse_formula(item)) for item in premises]
    normalized_conclusion = lv.fmt(lv.parse_formula(conclusion))
    return normalized_premises, normalized_conclusion


def _formulas_equivalent(left, right):
    left_node = lv.parse_formula(left)
    right_node = lv.parse_formula(right)
    return (
        lv.entails([left_node], right_node)[0]
        and lv.entails([right_node], left_node)[0]
    )


def _premises_conjunction(premises):
    nodes = [lv.parse_formula(item) for item in premises]
    conjunction = nodes[0]
    for node in nodes[1:]:
        conjunction = ("and", conjunction, node)
    return lv.fmt(conjunction)


def _arguments_semantically_equivalent(left, right):
    left_premises, left_conclusion = left
    right_premises, right_conclusion = right
    return (
        _formulas_equivalent(
            _premises_conjunction(left_premises),
            _premises_conjunction(right_premises),
        )
        and _formulas_equivalent(left_conclusion, right_conclusion)
    )


def verify_generated_response(task, prompt, expected, generated):
    not_applicable = {
        "applicable": False,
        "verified": None,
        "status": "not_applicable",
        "reason": "La salida no contiene formulas proposicionales verificables.",
    }
    if task == "extract":
        return not_applicable
    if task not in {"prove", "formalize"}:
        return not_applicable

    response = _parse_json_object(generated)
    if response is None:
        return {
            "applicable": True,
            "verified": False,
            "status": "invalid_response",
            "reason": "La respuesta generada no contiene un objeto JSON.",
        }

    if task == "prove":
        prompt_argument = _parse_prove_prompt(prompt)
        if prompt_argument is None:
            return {
                "applicable": True,
                "verified": False,
                "status": "invalid_prompt",
                "reason": "No se pudieron extraer premisas y conclusion del prompt.",
            }
        prompt_premises, prompt_conclusion = prompt_argument
        try:
            normalized_prompt = _normalize_argument(prompt_premises, prompt_conclusion)
            semantic_report = lv.check_argument(*normalized_prompt)
        except lv.FormulaError as exc:
            return {
                "applicable": True,
                "verified": False,
                "status": "invalid_prompt",
                "reason": str(exc),
            }

        claimed_valid = response.get("valid")
        if type(claimed_valid) is not bool:
            return {
                "applicable": True,
                "verified": False,
                "status": "missing_validity_claim",
                "semantic_valid": semantic_report["valid"],
            }
        claim_matches_semantics = claimed_valid is semantic_report["valid"]

        if claimed_valid:
            proof = response.get("proof")
            if not isinstance(proof, str) or not proof.strip():
                return {
                    "applicable": True,
                    "verified": False,
                    "status": "missing_proof",
                    "semantic_valid": semantic_report["valid"],
                    "claim_matches_semantics": claim_matches_semantics,
                }

            proof_report = lv.verify_proof(proof)
            proof_matches_prompt = False
            if proof_report.ok and proof_report.conclusion is not None:
                try:
                    proof_argument = _normalize_argument(
                        proof_report.premises,
                        proof_report.conclusion,
                    )
                    proof_matches_prompt = proof_argument == normalized_prompt
                except (TypeError, ValueError):
                    proof_matches_prompt = False
            proof_verified = (
                proof_report.ok
                and proof_report.format_ok
                and proof_report.sound
                and proof_report.rules_ok
                and proof_report.argument_valid is True
                and proof_matches_prompt
            )
            verified = (
                semantic_report["valid"] is True
                and claim_matches_semantics
                and proof_verified
            )
            return {
                "applicable": True,
                "verified": verified,
                "status": "verified_valid_proof" if verified else "invalid_proof_or_claim",
                "semantic_valid": semantic_report["valid"],
                "claim_matches_semantics": claim_matches_semantics,
                "proof_report": {
                    "ok": proof_report.ok,
                    "format_ok": proof_report.format_ok,
                    "sound": proof_report.sound,
                    "rules_ok": proof_report.rules_ok,
                    "argument_valid": proof_report.argument_valid,
                    "matches_prompt": proof_matches_prompt,
                    "error_codes": sorted(proof_report.error_codes()),
                },
            }

        countermodel = response.get("countermodel")
        countermodel_valid = False
        if (
            semantic_report["valid"] is False
            and isinstance(countermodel, dict)
            and set(countermodel) == set(semantic_report["countermodel"])
            and all(type(value) is bool for value in countermodel.values())
        ):
            premise_nodes = [lv.parse_formula(item) for item in normalized_prompt[0]]
            conclusion_node = lv.parse_formula(normalized_prompt[1])
            countermodel_valid = (
                all(lv.evaluate(node, countermodel) for node in premise_nodes)
                and not lv.evaluate(conclusion_node, countermodel)
            )
        verified = claim_matches_semantics and countermodel_valid
        return {
            "applicable": True,
            "verified": verified,
            "status": "verified_countermodel" if verified else "invalid_claim_or_countermodel",
            "semantic_valid": semantic_report["valid"],
            "claim_matches_semantics": claim_matches_semantics,
            "countermodel_valid": countermodel_valid,
        }

    expected_object = _parse_json_object(expected)
    if expected_object is None:
        return {
            "applicable": True,
            "verified": False,
            "status": "invalid_reference",
            "reason": "La referencia esperada no contiene un objeto JSON.",
        }
    try:
        predicted_argument = _normalize_argument(
            response.get("premises"), response.get("conclusion")
        )
        expected_argument = _normalize_argument(
            expected_object.get("premises"), expected_object.get("conclusion")
        )
        predicted_semantics = lv.check_argument(*predicted_argument)
        expected_semantics = lv.check_argument(*expected_argument)
        formulas_semantically_equivalent = _arguments_semantically_equivalent(
            predicted_argument,
            expected_argument,
        )
    except lv.FormulaError as exc:
        return {
            "applicable": True,
            "verified": False,
            "status": "invalid_formula",
            "reason": str(exc),
        }
    except ValueError as exc:
        return {
            "applicable": True,
            "verified": False,
            "status": "malformed_argument",
            "reason": str(exc),
        }

    formulas_match = predicted_argument == expected_argument
    validity_matches = predicted_semantics["valid"] is expected_semantics["valid"]
    verified = formulas_semantically_equivalent and validity_matches
    return {
        "applicable": True,
        "verified": verified,
        "status": "verified_formalization" if verified else "formalization_mismatch",
        "formulas_match_reference": formulas_match,
        "formulas_semantically_equivalent": formulas_semantically_equivalent,
        "semantic_valid": predicted_semantics["valid"],
        "reference_semantic_valid": expected_semantics["valid"],
        "validity_matches_reference": validity_matches,
    }

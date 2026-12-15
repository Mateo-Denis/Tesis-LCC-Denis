"""
Generadores formales para argumentos válidos e inválidos de lógica proposicional.
"""

from __future__ import annotations

import random
from typing import Any, Dict, List, Optional, Tuple

import logic_verifier as lv


class ProofSpec:
    def __init__(
        self,
        premises: List[Tuple],
        conclusion: Tuple,
        lines: List[Dict[str, Any]],
        rules_used: List[str],
        schema_id: int,
        proof: str,
    ):
        self.premises = premises
        self.conclusion = conclusion
        self.lines = lines
        self.rules_used = rules_used
        self.schema_id = schema_id
        self.proof = proof


VALID_SCHEMA_CATALOG: Dict[int, Dict[str, Any]] = {
    1: {"premises": ["a → b", "a"], "conclusion": "b", "rule": "Modus Ponens", "refs": [1, 2]},
    2: {"premises": ["a → b", "¬b"], "conclusion": "¬a", "rule": "Modus Tollens", "refs": [1, 2]},
    3: {"premises": ["a → b", "b → c"], "conclusion": "a → c", "rule": "Hypothetical Syllogism", "refs": [1, 2]},
    4: {"premises": ["a ∨ b", "¬a"], "conclusion": "b", "rule": "Disjunctive Syllogism", "refs": [1, 2]},
    5: {"premises": ["a ∨ b", "¬b"], "conclusion": "a", "rule": "Disjunctive Syllogism", "refs": [1, 2]},
    6: {"premises": ["a ∧ b"], "conclusion": "a", "rule": "Conjunction Elimination", "refs": [1]},
    7: {"premises": ["a ∧ b"], "conclusion": "b", "rule": "Conjunction Elimination", "refs": [1]},
    8: {"premises": ["a", "b"], "conclusion": "a ∧ b", "rule": "Conjunction Introduction", "refs": [1, 2]},
    9: {"premises": ["a"], "conclusion": "a ∨ b", "rule": "Disjunction Introduction", "refs": [1]},
    10: {"premises": ["b"], "conclusion": "a ∨ b", "rule": "Disjunction Introduction", "refs": [1]},
    11: {"premises": ["¬¬a"], "conclusion": "a", "rule": "Double Negation Elimination", "refs": [1]},
    12: {"premises": ["a"], "conclusion": "¬¬a", "rule": "Double Negation Introduction", "refs": [1]},
    13: {"premises": ["a ↔ b", "a"], "conclusion": "b", "rule": "Biconditional Elimination", "refs": [1, 2]},
    14: {"premises": ["a ↔ b", "b"], "conclusion": "a", "rule": "Biconditional Elimination", "refs": [1, 2]},
    15: {"premises": ["a → b", "b → a"], "conclusion": "a ↔ b", "rule": "Biconditional Introduction", "refs": [1, 2]},
    16: {"premises": ["a", "¬a"], "conclusion": "b", "rule": "Explosion", "refs": [1, 2]},
    17: {"premises": ["¬(a ∧ b)"], "conclusion": "¬a ∨ ¬b", "rule": "De Morgan's Law", "refs": [1]},
    18: {"premises": ["¬(a ∨ b)"], "conclusion": "¬a ∧ ¬b", "rule": "De Morgan's Law", "refs": [1]},
    19: {"premises": ["a ∧ b"], "conclusion": "¬(¬a ∨ ¬b)", "rule": "De Morgan's Law", "refs": [1]},
    20: {"premises": ["a ∨ b"], "conclusion": "¬(¬a ∧ ¬b)", "rule": "De Morgan's Law", "refs": [1]},
    21: {"premises": ["a ∧ b → c", "a ∧ b"], "conclusion": "c", "rule": "Modus Ponens", "refs": [1, 2]},
    22: {"premises": ["a → ¬b", "b"], "conclusion": "¬a", "rule": "Modus Tollens", "refs": [1, 2]},
    23: {"premises": ["¬a → b", "b → c"], "conclusion": "¬a → c", "rule": "Hypothetical Syllogism", "refs": [1, 2]},
    24: {"premises": ["a ∧ (b ∧ c)"], "conclusion": "b", "rule": "Conjunction Elimination", "refs": [1]},
    25: {
        "proof": (
            "1. Original Premise: a → b\n"
            "2. Original Premise: b → c\n"
            "3. Original Premise: c → d\n"
            "4. Derived Step: a → c (From 1 and 2, Hypothetical Syllogism)\n"
            "5. Conclusion: a → d (From 4 and 3, Hypothetical Syllogism)"
        )
    },
    26: {
        "proof": (
            "1. Original Premise: a → b\n"
            "2. Original Premise: b → c\n"
            "3. Original Premise: a\n"
            "4. Derived Step: b (From 1 and 3, Modus Ponens)\n"
            "5. Conclusion: c (From 2 and 4, Modus Ponens)"
        )
    },
    27: {
        "proof": (
            "1. Original Premise: a → b\n"
            "2. Original Premise: b → c\n"
            "3. Original Premise: c → d\n"
            "4. Original Premise: a\n"
            "5. Derived Step: b (From 1 and 4, Modus Ponens)\n"
            "6. Derived Step: c (From 2 and 5, Modus Ponens)\n"
            "7. Conclusion: d (From 3 and 6, Modus Ponens)"
        )
    },
    28: {
        "proof": (
            "1. Original Premise: a → b\n"
            "2. Original Premise: b → c\n"
            "3. Original Premise: c → d\n"
            "4. Original Premise: ¬d\n"
            "5. Derived Step: ¬c (From 3 and 4, Modus Tollens)\n"
            "6. Derived Step: ¬b (From 2 and 5, Modus Tollens)\n"
            "7. Conclusion: ¬a (From 1 and 6, Modus Tollens)"
        )
    },
    29: {
        "proof": (
            "1. Original Premise: a ∧ b\n"
            "2. Original Premise: b → c\n"
            "3. Original Premise: c → d\n"
            "4. Derived Step: b (From 1, Conjunction Elimination)\n"
            "5. Derived Step: c (From 2 and 4, Modus Ponens)\n"
            "6. Conclusion: d (From 3 and 5, Modus Ponens)"
        )
    },
    30: {
        "proof": (
            "1. Original Premise: a ∨ b\n"
            "2. Original Premise: ¬a\n"
            "3. Original Premise: b → c\n"
            "4. Original Premise: c → d\n"
            "5. Derived Step: b (From 1 and 2, Disjunctive Syllogism)\n"
            "6. Derived Step: c (From 3 and 5, Modus Ponens)\n"
            "7. Conclusion: d (From 4 and 6, Modus Ponens)"
        )
    },
    31: {
        "proof": (
            "1. Original Premise: a ↔ b\n"
            "2. Original Premise: b → c\n"
            "3. Original Premise: c → d\n"
            "4. Original Premise: a\n"
            "5. Derived Step: b (From 1 and 4, Biconditional Elimination)\n"
            "6. Derived Step: c (From 2 and 5, Modus Ponens)\n"
            "7. Conclusion: d (From 3 and 6, Modus Ponens)"
        )
    },
    32: {
        "proof": (
            "1. Original Premise: a → b\n"
            "2. Original Premise: a → c\n"
            "3. Original Premise: b ∧ c → d\n"
            "4. Original Premise: a\n"
            "5. Derived Step: b (From 1 and 4, Modus Ponens)\n"
            "6. Derived Step: c (From 2 and 4, Modus Ponens)\n"
            "7. Derived Step: b ∧ c (From 5 and 6, Conjunction Introduction)\n"
            "8. Conclusion: d (From 3 and 7, Modus Ponens)"
        )
    },
    33: {
        "proof": (
            "1. Original Premise: (a ↔ b) → a\n"
            "2. Original Premise: ¬((a ↔ b) → a)\n"
            "3. Conclusion: c ↔ d (From 1 and 2, Explosion)"
        )
    },
    34: {
        "proof": (
            "1. Original Premise: (a ↔ b) → a\n"
            "2. Original Premise: ¬((a ↔ b) → a)\n"
            "3. Conclusion: c (From 1 and 2, Explosion)"
        )
    },
    35: {
        "proof": (
            "1. Original Premise: (e ↔ f) ∧ (h → (i ↔ j))\n"
            "2. Original Premise: (h → (i ↔ j)) → k\n"
            "3. Original Premise: k → n\n"
            "4. Derived Step: h → (i ↔ j) (From 1, Conjunction Elimination)\n"
            "5. Derived Step: k (From 2 and 4, Modus Ponens)\n"
            "6. Conclusion: n (From 3 and 5, Modus Ponens)"
        )
    },
    36: {
        "proof": (
            "1. Original Premise: b → (c ↔ d)\n"
            "2. Conclusion: ¬¬(b → (c ↔ d)) "
            "(From 1, Double Negation Introduction)"
        )
    },
    37: {
        "proof": (
            "1. Original Premise: ¬¬(b → (c ↔ d))\n"
            "2. Conclusion: b → (c ↔ d) "
            "(From 1, Double Negation Elimination)"
        )
    },
}

CURATED_PROOF_SCHEMA_IDS = (33, 34, 35, 36, 37)


def generate_valid_proof(
    rng: random.Random, config: Optional[Dict[str, Any]] = None
) -> ProofSpec:
    config = config or {}
    schema_ids = config.get("schema_ids", list(VALID_SCHEMA_CATALOG))
    if not schema_ids:
        raise ValueError("schema_ids must contain at least one valid schema ID.")
    unknown_ids = set(schema_ids).difference(VALID_SCHEMA_CATALOG)
    if unknown_ids:
        raise ValueError(f"Unknown valid schema IDs: {sorted(unknown_ids)}")
    return _generate_from_schema(rng, rng.choice(schema_ids))


def _generate_from_schema(rng: random.Random, schema_id: int) -> ProofSpec:
    try:
        schema = VALID_SCHEMA_CATALOG[schema_id]
    except KeyError as exc:
        raise ValueError(f"Unknown valid schema ID: {schema_id}") from exc

    if "proof" in schema:
        report = lv.verify_proof(schema["proof"])
        if not report.ok or report.argument_valid is not True:
            raise ValueError(
                f"Multistep schema {schema_id} failed proof verification: "
                f"{sorted(report.error_codes())}"
            )
        premises = [
            line.formula
            for line in report.lines
            if line.kind == "premise" and line.formula is not None
        ]
        conclusion_line = next(
            (line for line in report.lines if line.kind == "conclusion"), None
        )
        if conclusion_line is None or conclusion_line.formula is None:
            raise ValueError(f"Multistep schema {schema_id} has no parsed conclusion.")
        rules = list(dict.fromkeys(
            line.rule for line in report.lines if line.rule
        ))
        return ProofSpec(
            premises,
            conclusion_line.formula,
            report.lines,
            rules,
            schema_id,
            schema["proof"],
        )

    premises = [lv.parse_formula(text) for text in schema["premises"]]
    conclusion = lv.parse_formula(schema["conclusion"])
    refs = schema["refs"]
    proof_lines = [
        f"{idx}. Original Premise: {lv.fmt(premise)}"
        for idx, premise in enumerate(premises, 1)
    ]
    cited_lines = " and ".join(str(ref) for ref in refs)
    proof_lines.append(
        f"{len(premises) + 1}. Conclusion: {lv.fmt(conclusion)} "
        f"(From {cited_lines}, {schema['rule']})"
    )
    lines = [
        {"kind": "premise", "formula": premise, "rule": None, "refs": []}
        for premise in premises
    ]
    lines.append(
        {
            "kind": "conclusion",
            "formula": conclusion,
            "rule": schema["rule"],
            "refs": refs,
        }
    )
    return ProofSpec(
        premises,
        conclusion,
        lines,
        [schema["rule"]],
        schema_id,
        "\n".join(proof_lines),
    )


FALLACY_CATALOG: Dict[str, Dict[str, Any]] = {
    "affirming_the_consequent": {
        "premises": ["a → b", "b"],
        "conclusion": "a",
        "claimed_rule": "Modus Ponens",
    },
    "denying_the_antecedent": {
        "premises": ["a → b", "¬a"],
        "conclusion": "¬b",
        "claimed_rule": "Modus Tollens",
    },
    "affirming_a_disjunct": {
        "premises": ["a ∨ b", "a"],
        "conclusion": "¬b",
        "claimed_rule": "Disjunctive Syllogism",
    },
    "converse": {
        "premises": ["a → b"],
        "conclusion": "b → a",
        "claimed_rule": "Conditional Proof",
    },
    "inverse": {
        "premises": ["a → b"],
        "conclusion": "¬a → ¬b",
        "claimed_rule": "Conditional Proof",
    },
    "shared_consequent": {
        "premises": ["a → b", "c → b"],
        "conclusion": "a → c",
        "claimed_rule": "Hypothetical Syllogism",
    },
    "missing_premise_chain": {
        "premises": ["a → b", "b → c"],
        "conclusion": "c",
        "claimed_rule": "Modus Ponens",
    },
    "denying_a_conjunct": {
        "premises": ["¬(a ∧ b)", "¬a"],
        "conclusion": "b",
        "claimed_rule": "Disjunctive Syllogism",
    },
    "antecedent_weakening": {
        "premises": ["(a ∧ b) → c"],
        "conclusion": "a → c",
        "claimed_rule": "Conditional Proof",
    },
    "biconditional_from_one_direction": {
        "premises": ["a → b"],
        "conclusion": "a ↔ b",
        "claimed_rule": "Biconditional Introduction",
    },
    "incomplete_hypothetical_chain": {
        "premises": ["a → b", "c → d", "a"],
        "conclusion": "d",
        "claimed_rule": "Hypothetical Syllogism",
    },
    "conjunction_to_biconditional": {
        "premises": ["a ∧ b"],
        "conclusion": "a ↔ c",
        "claimed_rule": "Biconditional Introduction",
    },
}


def generate_invalid_from_schema(
    rng: random.Random, name: str, config: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    try:
        catalog_item = FALLACY_CATALOG[name]
    except KeyError as exc:
        raise ValueError(f"Unknown fallacy type: {name}") from exc

    premises_text = catalog_item["premises"]
    conclusion_text = catalog_item["conclusion"]
    premises = [lv.parse_formula(text) for text in premises_text]
    conclusion = lv.parse_formula(conclusion_text)
    valid, countermodel = lv.entails(premises, conclusion)
    if valid or countermodel is None:
        raise ValueError(f"Catalog entry '{name}' is not an invalid argument.")

    claimed_lines = [
        f"{idx}. Original Premise: {premise}"
        for idx, premise in enumerate(premises_text, 1)
    ]
    refs = " and ".join(str(i) for i in range(1, len(premises_text) + 1))
    claimed_lines.append(
        f"{len(premises_text) + 1}. Conclusion: {conclusion_text} "
        f"(From {refs}, {catalog_item['claimed_rule']})"
    )
    return {
        "fallacy_type": name,
        "premises": premises,
        "conclusion": conclusion,
        "premises_formal": premises_text,
        "conclusion_formal": conclusion_text,
        "claimed_proof": "\n".join(claimed_lines),
        "countermodel": countermodel,
    }

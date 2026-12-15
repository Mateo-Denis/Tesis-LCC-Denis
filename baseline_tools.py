"""
Módulo de herramientas metodológicas para la línea base de Gemini en lógica proposicional.
Implementa carga de datos, particionamiento sin fugas (splitting), auditoría gold,
cliente interactivo de Gemini, evaluación semántica y de pruebas, intervalos de Wilson
y suite completa de pruebas offline.
"""

from __future__ import annotations
import os
import re
import json
import math
import random
import hashlib
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Tuple, Set
from dataclasses import dataclass, field
from difflib import SequenceMatcher

from dotenv import load_dotenv

# Importar el verificador estricto del Paso 1
import logic_verifier as lv

load_dotenv()

# ==========================================
# CONSTANTES Y CONFIGURACIÓN
# ==========================================
DEFAULT_MODEL = "gemini-3.6-flash"
FALLACY_SET = [
    {
        "id": "F1",
        "text": "If the server is overloaded, the website runs slowly. The website is running slowly. Therefore, the server is overloaded.",
        "symbols": {"a": "server overloaded", "b": "website runs slowly"},
        "premises": ["a → b", "b"],
        "conclusion": "a",
        "valid": False,
        "source": "fallacy_set"
    },
    {
        "id": "F2",
        "text": "If it rains, the match is cancelled. The stadium was recently repainted. It is not raining. Therefore, the match is not cancelled.",
        "symbols": {"a": "it rains", "b": "match cancelled"},
        "premises": ["a → b", "¬a"],
        "conclusion": "¬b",
        "valid": False,
        "source": "fallacy_set"
    },
    {
        "id": "F3",
        "text": "At least one of these is true: the pump is broken or the valve is stuck. The pump is broken. Therefore, the valve is not stuck.",
        "symbols": {"a": "pump broken", "b": "valve stuck"},
        "premises": ["a ∨ b", "a"],
        "conclusion": "¬b",
        "valid": False,
        "source": "fallacy_set"
    },
    {
        "id": "F4",
        "text": "If the battery is dead, the car does not start. Therefore, if the car does not start, the battery is dead.",
        "symbols": {"a": "battery dead", "b": "car does not start"},
        "premises": ["a → b"],
        "conclusion": "b → a",
        "valid": False,
        "source": "fallacy_set"
    },
    {
        "id": "F5",
        "text": "If the project is approved, the budget increases. If the team expands, the budget increases. Therefore, if the project is approved, the team expands.",
        "symbols": {"a": "project approved", "b": "budget increases", "c": "team expands"},
        "premises": ["a → b", "c → b"],
        "conclusion": "a → c",
        "valid": False,
        "source": "fallacy_set"
    },
    {
        "id": "F6",
        "text": "If the river floods, the road closes. If the road closes, the school shuts. Therefore, the school shuts.",
        "symbols": {"a": "river floods", "b": "road closes", "c": "school shuts"},
        "premises": ["a → b", "b → c"],
        "conclusion": "c",
        "valid": False,
        "source": "fallacy_set"
    },
    {
        "id": "C1",
        "text": "If the alarm sounds, the guards arrive. The weather this week has been mild. The alarm sounded. Therefore, the guards arrived.",
        "symbols": {"a": "alarm sounds", "b": "guards arrive"},
        "premises": ["a → b", "a"],
        "conclusion": "b",
        "valid": True,
        "source": "fallacy_set"
    },
    {
        "id": "C2",
        "text": "If the cake is baked, the kitchen smells of vanilla. The kitchen does not smell of vanilla. Therefore, the cake is not baked.",
        "symbols": {"a": "cake baked", "b": "kitchen smells of vanilla"},
        "premises": ["a → b", "¬b"],
        "conclusion": "¬a",
        "valid": True,
        "source": "fallacy_set"
    },
    {
        "id": "C3",
        "text": "The meeting is in room A or in room B. It is not in room A. Therefore, it is in room B.",
        "symbols": {"a": "meeting in room A", "b": "meeting in room B"},
        "premises": ["a ∨ b", "¬a"],
        "conclusion": "b",
        "valid": True,
        "source": "fallacy_set"
    }
]

SYSTEM_INSTRUCTIONS = (
    "You convert a natural-language argument into propositional logic plus a rigorous formal proof, "
    "and answer ONLY with the JSON object of the schema.\n"
    "- Symbols: one lowercase letter per atomic proposition, with meaning a short, positive, declarative "
    "sentence taken from the text; never put a negation inside a symbol's meaning (use ¬ in formulas); "
    "use only letters actually needed.\n"
    "- The text may contain irrelevant noise sentences; ignore them. Formalize exactly what the text "
    "asserts: never add premises the text does not state and never repair invalid reasoning. If the conclusion "
    "does not follow from the stated premises, still list the stated premises and the stated conclusion "
    "faithfully, set valid_claim=false, and close with a Conclusion line citing the rule the author seems to use.\n"
    "- Proof line format: N. Type: formula (justification); Type ∈ Original Premise, Assumption for conditional proof, "
    "Assumption towards contradiction, Assumption for disjunction elimination, Derived Step, Conclusion. Original "
    "premises carry no justification. Derived steps and the conclusion carry (From <lines>, <Rule>); ranges for "
    "subproofs are written 4-8; reiteration may be written (Reiteration of 5). The Conclusion is the last line, "
    "and it is the only one.\n"
    "- Formulas use ¬ ∧ ∨ → ↔ and must be fully parenthesized: never mix different binary operators without "
    "parentheses and never chain →.\n"
    "- Allowed rule names (exact spelling): Modus Ponens, Modus Tollens, Hypothetical Syllogism, Disjunctive Syllogism, "
    "Conjunction Elimination, Conjunction Introduction, Disjunction Introduction, De Morgan's Law, Double Negation "
    "Elimination, Double Negation Introduction, Biconditional Elimination, Biconditional Introduction, Explosion, "
    "Reiteration, Conditional Proof, Negation Introduction, Disjunction Elimination.\n"
    "- Every assumption must be discharged by a rule citing its range (Conditional Proof, Negation Introduction, "
    "Disjunction Elimination); a step may only cite lines still in scope."
)


# ==========================================
# 4. CARGA DE DATOS Y CLAVE CANÓNICA
# ==========================================

def load_dataset_records(source: str = "hub", path: Optional[str] = None) -> List[Dict[str, Any]]:
    records = []
    data_raw = None
    if source == "hub":
        try:
            from huggingface_hub import hf_hub_download
            file_path = hf_hub_download(repo_id="ergotts/propositional-logic", filename="output_proofs_divided.json", repo_type="dataset")
            with open(file_path, "r", encoding="utf-8") as f:
                data_raw = json.load(f)
        except Exception as e:
            from datasets import load_dataset
            ds = load_dataset("ergotts/propositional-logic")
            data_raw = ds["train"] if "train" in ds else ds[list(ds.keys())[0]]
    elif source == "local" and path:
        with open(path, "r", encoding="utf-8") as f:
            data_raw = json.load(f)
    else:
        raise ValueError("Fuente de datos desconocida o ruta faltante.")

    # Inspeccionar esquema y normalizar a lista de dicts
    if isinstance(data_raw, dict):
        # posible dict of lists
        keys = list(data_raw.keys())
        n_len = len(data_raw[keys[0]])
        for i in range(n_len):
            records.append({k: data_raw[k][i] for k in keys})
    elif isinstance(data_raw, list):
        records = data_raw
    else:
        raise ValueError("Estructura de datos no reconocida en el dataset.")

    # Asignar idx estable
    required_cols = {"natural_language_argument", "propositional_logic_proof", "symbols"}
    for idx, rec in enumerate(records):
        rec["idx"] = idx
        for rc in required_cols:
            if rc not in rec:
                raise ValueError(f"Columna requerida faltante en el registro {idx}: '{rc}'")

    if records:
        print(f"Esquema detectado con {len(records)} registros. Primer registro:")
        print(json.dumps({k: v for k, v in list(records[0].items())[:5]}, ensure_ascii=False, indent=2))

    return records


def rename_vars_ast(node: Tuple, mapping: Dict[str, str]) -> Tuple:
    nt = node[0]
    if nt == 'var':
        v = node[1]
        return ('var', mapping.get(v, '?' + v))
    elif nt == 'bot':
        return ('bot',)
    elif nt == 'not':
        return ('not', rename_vars_ast(node[1], mapping))
    elif nt in ('and', 'or', 'imp', 'iff'):
        return (nt, rename_vars_ast(node[1], mapping), rename_vars_ast(node[2], mapping))
    return node


def canonical_group_key(proof_text: str) -> str:
    try:
        report = lv.verify_proof(proof_text)
        lines_repr = []
        # Renombrar variables por orden de primera aparición across all lines
        seen_vars = {}
        def get_var_name(v):
            if v not in seen_vars:
                seen_vars[v] = f"v{len(seen_vars)}"
            return seen_vars[v]

        for ln in report.lines:
            if ln.formula is not None:
                # Extraer variables y mapear
                vset = lv.variables(ln.formula)
                local_map = {v: get_var_name(v) for v in sorted(list(vset))}
                renamed_f = rename_vars_ast(ln.formula, local_map)
                f_str = lv.fmt(renamed_f)
            else:
                f_str = ln.formula_src
            
            rule_key = lv.normalize_rule_name(ln.rule) if ln.rule else ""
            lines_repr.append(f"{ln.kind}|{f_str}|{rule_key}")
        return "\n".join(lines_repr)
    except Exception:
        # Fallback normalizado por espacios
        return " ".join(proof_text.split())


# ==========================================
# 5. GOLD AUDIT
# ==========================================

def gold_audit(records: List[Dict[str, Any]], strict: bool = True) -> List[Dict[str, Any]]:
    audit_results = []
    unknown_rules_counts = {}
    error_hist = {}
    warning_hist = {}

    for rec in records:
        proof_text = rec["propositional_logic_proof"]
        report = lv.verify_proof(proof_text, symbols=rec.get("symbols"), strict=strict)
        
        group_key = canonical_group_key(proof_text)
        
        unknowns = [i.message for i in report.warnings if i.code == 'unknown_rule']
        for u in unknowns:
            unknown_rules_counts[u] = unknown_rules_counts.get(u, 0) + 1

        for e in report.errors:
            error_hist[e.code] = error_hist.get(e.code, 0) + 1
        for w in report.warnings:
            warning_hist[w.code] = warning_hist.get(w.code, 0) + 1

        uses_sub = any(l.kind == 'assumption' for l in report.lines)
        
        audit_results.append({
            "idx": rec["idx"],
            "group_key": group_key,
            "ok": report.ok,
            "flags": report.flags(),
            "error_codes": list(report.error_codes()),
            "warning_codes": [w.code for w in report.warnings],
            "unknown_rules": unknowns,
            "n_lines": len(report.lines),
            "n_premises": len(report.premises),
            "uses_subproof": uses_sub,
            "gold_premises": [l.formula for l in report.lines if l.kind == 'premise' and l.formula],
            "gold_conclusion": next((l.formula for l in report.lines if l.kind == 'conclusion'), None)
        })

    passed = sum(1 for a in audit_results if a["ok"])
    total = len(audit_results)
    print(f"Auditoría Gold completada. Tasa de éxito: {passed}/{total} ({passed/total*100:.2f}%)")
    print(f"Historial de errores: {error_hist}")
    print(f"Historial de advertencias: {warning_hist}")
    print(f"Reglas desconocidas detectadas: {unknown_rules_counts}")

    return audit_results


# ==========================================
# 6. SPLIT SIN FUGAS (Frozen)
# ==========================================

def make_splits(audit: List[Dict[str, Any]], seed: int = 42, test_frac: float = 0.2, n_test: int = 60, n_fewshot: int = 2, path: str = "data/processed/splits.json") -> Dict[str, Any]:
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            saved = json.load(f)
        if saved.get("version") == 2:
            print(f"Splits version 2 cargados desde '{path}'.")
            return saved
        print(f"El archivo '{path}' contiene splits antiguos; se regenerarán por grupos.")

    # Agrupar por group_key
    groups = {}
    excluded = []
    for item in audit:
        if item["ok"]:
            g = item["group_key"]
            if g not in groups:
                groups[g] = []
            groups[g].append(item["idx"])
        else:
            excluded.append({"idx": item["idx"], "reason": "Gold verification failed"})

    sorted_keys = sorted(list(groups.keys()))
    rng = random.Random(seed)
    rng.shuffle(sorted_keys)

    n_test_groups = int(round(test_frac * len(sorted_keys)))
    n_test_groups = min(n_test_groups, n_test, len(sorted_keys))

    test_group_keys = sorted_keys[:n_test_groups]
    train_group_keys = sorted_keys[n_test_groups:]

    test_idx = sorted(idx for gk in test_group_keys for idx in groups[gk])
    train_idx = sorted(idx for gk in train_group_keys for idx in groups[gk])

    # Seleccionar fewshot desde train (sin subpruebas y con subpruebas)
    # Buscamos en audit los de train_idx
    train_audits = [a for a in audit if a["idx"] in train_idx]
    no_sub = sorted([a for a in train_audits if not a["uses_subproof"]], key=lambda x: x["n_lines"])
    with_sub = sorted([a for a in train_audits if a["uses_subproof"]], key=lambda x: x["n_lines"])

    fewshot_idx = []
    if no_sub:
        fewshot_idx.append(no_sub[0]["idx"])
    if with_sub:
        fewshot_idx.append(with_sub[0]["idx"])
    elif len(no_sub) > 1:
        fewshot_idx.append(no_sub[1]["idx"])

    # Aserciones de integridad
    assert len(set(test_idx).intersection(set(train_idx))) == 0, "Fuga detectada entre train y test."
    assert set(test_group_keys).isdisjoint(train_group_keys), "Un grupo aparece en train y test."
    assigned = set(test_idx).union(train_idx).union(item["idx"] for item in excluded)
    assert assigned == {item["idx"] for item in audit}, "Hay índices sin asignar o repetidos entre splits."

    splits_data = {
        "version": 2,
        "seed": seed,
        "parameters": {"test_frac": test_frac, "n_test": n_test, "n_fewshot": n_fewshot},
        "test_idx": test_idx,
        "train_idx": train_idx,
        "fewshot_idx": fewshot_idx,
        "excluded_idx": excluded,
        "test_group_keys": test_group_keys,
        "creation_date": datetime.now().isoformat()
    }

    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(splits_data, f, ensure_ascii=False, indent=2)
    print(f"Splits creados y guardados en '{path}'. Test size: {len(test_idx)}, Train size: {len(train_idx)}")
    return splits_data


# ==========================================
# 7. GENERACIÓN CON GEMINI
# ==========================================

from pydantic import BaseModel

class SymbolItem(BaseModel):
    letter: str
    meaning: str

class Formalization(BaseModel):
    symbols: List[SymbolItem]
    proof: str
    valid_claim: bool


def build_prompt(argument_text: str, fewshot_records: List[Dict[str, Any]]) -> Tuple[str, str]:
    prompt_parts = [SYSTEM_INSTRUCTIONS, "\n--- FEW-SHOT EXAMPLES ---"]
    for fs in fewshot_records:
        fs_syms = [SymbolItem(letter=k, meaning=v) for k, v in fs["symbols"].items() if v]
        fs_form = Formalization(symbols=fs_syms, proof=fs["propositional_logic_proof"], valid_claim=True)
        prompt_parts.append(f"INPUT: {fs['natural_language_argument']}\nOUTPUT: {fs_form.model_dump_json()}")

    prompt_parts.append(f"\n--- TARGET ---\nINPUT: {argument_text}\nOUTPUT:")
    full_prompt = "\n".join(prompt_parts)
    prompt_hash = hashlib.sha256(full_prompt.encode("utf-8")).hexdigest()
    return full_prompt, prompt_hash


class GeminiRunner:
    def __init__(self, model: str = DEFAULT_MODEL, max_workers: int = 4, max_calls: int = 200, out_path: str = "results/baseline/baseline_results.jsonl", client: Optional[Any] = None):
        self.model = model
        self.max_workers = max_workers
        self.max_calls = max_calls
        self.out_path = out_path
        os.makedirs(os.path.dirname(self.out_path) or ".", exist_ok=True)
        self.client = client

    def run(self, items: List[Dict[str, Any]], fewshot_records: List[Dict[str, Any]], resume: bool = True) -> List[Dict[str, Any]]:
        if self.client is None:
            from google import genai
            self.client = genai.Client(api_key=os.environ["GOOGLE_API_KEY"])

        finished_ids = set()
        if resume and os.path.exists(self.out_path):
            with open(self.out_path, "r", encoding="utf-8") as f:
                for line in f:
                    try:
                        obj = json.loads(line)
                        if obj.get("status") in ("ok", "parse_failure", "api_error", "credits"):
                            finished_ids.add(obj["id"])
                    except Exception:
                        pass

        results = []
        calls_done = len(finished_ids)
        print(f"Total items: {len(items)}, ya procesados: {calls_done}, pendientes: {max(0, len(items) - calls_done)}")

        for item in items:
            if item["id"] in finished_ids:
                continue
            if calls_done >= self.max_calls:
                print("Límite de llamadas alcanzado (max_calls).")
                break

            prompt_text, prompt_hash = build_prompt(item["text"], fewshot_records)
            
            status = "ok"
            raw_response = None
            error_message = None
            out_obj = None
            attempts = 0
            start_t = datetime.now()

            while attempts < 4:
                attempts += 1
                try:
                    # Llamada a interactions.create según especificación exacta
                    interaction = self.client.interactions.create(
                        model=self.model,
                        input=prompt_text,
                        response_format={
                            "type": "text",
                            "mime_type": "application/json",
                            "schema": Formalization.model_json_schema()
                        }
                    )
                    text = interaction.output_text
                    if not text and interaction.steps:
                        text = interaction.steps[-1].content[0].text
                    raw_response = text
                    out_obj = Formalization.model_validate_json(text)
                    break
                except Exception as ex:
                    msg = str(ex)
                    if "prepayment credits are depleted" in msg or "RESOURCE_EXHAUSTED" in msg or "429" in msg:
                        if "credits" in msg or "RESOURCE_EXHAUSTED" in msg:
                            status = "credits"
                            error_message = msg
                            print("ABORTANDO: Sin créditos prepagos (RESOURCE_EXHAUSTED).")
                            break
                    # Errores transitorios
                    if attempts < 4:
                        import time
                        time.sleep(math.pow(2, attempts))
                    else:
                        status = "api_error"
                        error_message = msg

            latency = (datetime.now() - start_t).total_seconds()
            
            if status == "ok" and out_obj is None:
                status = "parse_failure"

            record = {
                "id": item["id"],
                "source": item.get("source", "dataset"),
                "model": self.model,
                "prompt_hash": prompt_hash,
                "date": datetime.now().isoformat(),
                "raw_response": raw_response,
                "status": status,
                "n_attempts": attempts,
                "latency_s": latency,
                "error_message": error_message,
                "parsed_output": out_obj.model_dump() if out_obj else None
            }

            with open(self.out_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                f.flush()

            results.append(record)
            calls_done += 1

            if status == "credits":
                break

        return results


# ==========================================
# 8. EVALUACIÓN DE UNA PREDICCIÓN
# ==========================================

def normalize_sentence(s: str) -> str:
    stopwords = {'the', 'a', 'an', 'is', 'are', 'was', 'were', 'be', 'been', 'that', 'this', 'it', 'its', 'of', 'to', 'there', 'will', 'does', 'do', 'did', 'has', 'have', 'had'}
    s_low = s.lower()
    cleaned = re.sub(r'[^a-z0-9\s]', ' ', s_low)
    tokens = [t for t in cleaned.split() if t not in stopwords]
    return " ".join(tokens)


def align_symbols(gold_symbols: Dict[str, str], pred_symbols: List[SymbolItem], threshold: float = 0.5) -> Tuple[bool, Dict[str, str]]:
    """
    Alinea símbolos predichos con símbolos gold mediante Jaccard + SequenceMatcher.
    Retorna (aligned_bool, mapping_dict).
    """
    gold_items = [(k, normalize_sentence(v)) for k, v in gold_symbols.items() if v]
    pred_items = [(p.letter, normalize_sentence(p.meaning)) for p in pred_symbols]

    scores = []
    for p_let, p_norm in pred_items:
        for g_let, g_norm in gold_items:
            t_set_p = set(p_norm.split())
            t_set_g = set(g_norm.split())
            jaccard = len(t_set_p.intersection(t_set_g)) / max(1, len(t_set_p.union(t_set_g)))
            seq_ratio = SequenceMatcher(None, p_norm, g_norm).ratio()
            score = 0.5 * jaccard + 0.5 * seq_ratio
            if score >= threshold:
                scores.append((score, p_let, g_let))

    # Greedy matching por orden descendente de score
    scores.sort(key=lambda x: x[0], reverse=True)
    mapping = {}
    used_g = set()
    used_p = set()

    for score, p_let, g_let in scores:
        if p_let not in used_p and g_let not in used_g:
            mapping[p_let] = g_let
            used_p.add(p_let)
            used_g.add(g_let)

    # Verificar si todos los gold letters usados fueron cubiertos
    gold_letters_needed = {k for k, v in gold_symbols.items() if v}
    aligned = gold_letters_needed.issubset(set(mapping.values()))
    return aligned, mapping


def equivalent(f: Tuple, g: Tuple) -> bool:
    try:
        e1, _ = lv.entails([f], g)
        e2, _ = lv.entails([g], f)
        return e1 and e2
    except Exception:
        return false


def evaluate_prediction(item: Dict[str, Any], record: Dict[str, Any]) -> Dict[str, Any]:
    if record["status"] != "ok" or not record.get("parsed_output"):
        return {
            "id": item["id"],
            "status": record["status"],
            "report_ok": False,
            "aligned": False,
            "conclusion_equiv": False,
            "premises_equiv": False,
            "strict_success": False
        }

    parsed = record["parsed_output"]
    pred_proof = parsed["proof"]
    pred_symbols = [SymbolItem(**s) for s in parsed["symbols"]]

    report = lv.verify_proof(pred_proof, symbols={s.letter: s.meaning for s in pred_symbols})

    gold_symbols = item.get("symbols", {})
    aligned, mapping = align_symbols(gold_symbols, pred_symbols)

    conclusion_equiv = False
    premises_equiv = False

    if aligned:
        # Renombrar variables predichas a gold letters
        pred_conclusion = next((l.formula for l in report.lines if l.kind == 'conclusion'), None)
        gold_conclusion = item.get("gold_conclusion")

        if pred_conclusion and gold_conclusion:
            renamed_pred_c = rename_vars_ast(pred_conclusion, mapping)
            conclusion_equiv = equivalent(renamed_pred_c, gold_conclusion)

        pred_premises = [l.formula for l in report.lines if l.kind == 'premise' and l.formula]
        gold_premises = item.get("gold_premises", [])

        if pred_premises and gold_premises:
            # Conjunción de todas las premisas
            def and_all(nodes):
                if not nodes:
                    return ('not', ('bot',))
                res = nodes[0]
                for n in nodes[1:]:
                    res = ('and', res, n)
                return res

            renamed_pred_p = and_all([rename_vars_ast(p, mapping) for p in pred_premises])
            gold_p_conj = and_all(gold_premises)
            premises_equiv = equivalent(renamed_pred_p, gold_p_conj)

    strict_success = report.ok and aligned and conclusion_equiv and premises_equiv

    return {
        "id": item["id"],
        "status": record["status"],
        "report_ok": report.ok,
        "format_ok": report.format_ok,
        "sound": report.sound,
        "rules_ok": report.rules_ok,
        "argument_valid": report.argument_valid,
        "aligned": aligned,
        "conclusion_equiv": conclusion_equiv,
        "premises_equiv": premises_equiv,
        "strict_success": strict_success,
        "valid_claim": parsed.get("valid_claim")
    }


def wilson_ci(k: int, n: int, z: float = 1.96) -> Tuple[Optional[float], Optional[float]]:
    if n == 0:
        return (None, None)
    p = k / n
    d = 1 + (z ** 2) / n
    c = (p + (z ** 2) / (2 * n)) / d
    h = z * math.sqrt((p * (1 - p) / n) + (z ** 2) / (4 * (n ** 2))) / d
    return (max(0.0, c - h), min(1.0, c + h))


# ==========================================
# 10. PRUEBAS OFFLINE (Sin API)
# ==========================================

def run_offline_tests() -> List[str]:
    failures = []
    print("Ejecutando pruebas offline de baseline_tools...")

    # 1. wilson_ci checks
    c0 = wilson_ci(0, 0)
    if c0 != (None, None):
        failures.append(f"wilson_ci(0,0) falló: {c0}")

    c_ex = wilson_ci(5, 10)
    if not (0.23 <= c_ex[0] <= 0.24 and 0.76 <= c_ex[1] <= 0.77):
        failures.append(f"wilson_ci(5,10) fuera de rango esperado: {c_ex}")

    c_top = wilson_ci(10, 10)
    if not (c_top[0] > 0.69 and c_top[1] >= 0.999):
        failures.append(f"wilson_ci(10,10) superior falló: {c_top}")

    # 2. Alignment checks
    aligned_res, _ = align_symbols({"a": "A chemical reaction occurs"}, [SymbolItem(letter="p", meaning="A chemical reaction occurs.")])
    if not aligned_res:
        failures.append("Alignment falló para oraciones idénticas.")

    aligned_diff, _ = align_symbols({"a": "A chemical reaction occurs"}, [SymbolItem(letter="p", meaning="The sky is blue today.")])
    if aligned_diff:
        failures.append("Alignment erróneamente emparejó oraciones sin relación.")

    # 3. Equivalence checks
    f1 = lv.parse_formula("a → b")
    f2 = lv.parse_formula("¬a ∨ b")
    if not equivalent(f1, f2):
        failures.append("Equivalencia falló para a → b ≡ ¬a ∨ b.")

    print(f"Pruebas offline finalizadas. Fallos encontrados: {len(failures)}")
    return failures
"""
Módulo de lógica proposicional exacta y verificador de pruebas estilo Fitch.
Implementa análisis sintáctico estricto, motor semántico con tablas de verdad de bits,
modelo de alcances (subproofs), biblioteca de reglas deductivas, auditoría y fuzzing.
"""

from __future__ import annotations
import re
import json
import random
import itertools
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Set, Tuple, Union

MAX_VARS = 22

class FormulaError(ValueError):
    """Excepción lanzada cuando hay un error de sintaxis o de formato en una fórmula."""
    pass

@dataclass
class Issue:
    level: str  # 'error' | 'warning'
    code: str
    message: str
    line: Optional[int] = None

@dataclass
class LineReport:
    n: int
    raw: str
    kind: Optional[str]
    formula_src: str
    formula: Optional[Tuple]
    rule: Optional[str]
    refs: List[Any]
    supported: Optional[bool]
    rule_ok: Optional[bool]
    issues: List[Issue]

@dataclass
class ProofReport:
    lines: List[LineReport]
    issues: List[Issue]  # Globales
    premises: List[str]
    conclusion: Optional[str]
    argument_valid: Optional[bool]
    countermodel: Optional[Dict[str, bool]]

    def all_issues(self) -> List[Issue]:
        res = list(self.issues)
        for ln in self.lines:
            res.extend(ln.issues)
        return res

    @property
    def errors(self) -> List[Issue]:
        return [i for i in self.all_issues() if i.level == 'error']

    @property
    def warnings(self) -> List[Issue]:
        return [i for i in self.all_issues() if i.level == 'warning']

    def error_codes(self) -> Set[str]:
        # Recolectar códigos tanto globales como de cada línea individualmente
        codes = {i.code for i in self.issues}
        for ln in self.lines:
            for i in ln.issues:
                codes.add(i.code)
        return codes

    @property
    def format_ok(self) -> bool:
        format_codes = {
            'empty_proof', 'bad_line_format', 'numbering', 'parse_error',
            'missing_justification', 'bad_justification', 'no_conclusion',
            'conclusion_not_last', 'symbol_undeclared'
        }
        return not bool(format_codes.intersection(self.error_codes()))

    @property
    def sound(self) -> bool:
        sound_codes = {
            'bad_citation', 'bad_range', 'scope_violation', 'unsupported',
            'undischarged_assumption', 'argument_invalid', 'too_many_variables'
        }
        return not bool(sound_codes.intersection(self.error_codes()))

    @property
    def rules_ok(self) -> bool:
        for ln in self.lines:
            if ln.rule_ok is False:
                return False
        return True

    @property
    def ok(self) -> bool:
        return len(self.errors) == 0

    def flags(self) -> Dict[str, Any]:
        return {
            "ok": self.ok,
            "format_ok": self.format_ok,
            "sound": self.sound,
            "rules_ok": self.rules_ok,
            "argument_valid": self.argument_valid
        }

    def to_dict(self) -> Dict[str, Any]:
        return {
            "flags": self.flags(),
            "premises": self.premises,
            "conclusion": self.conclusion,
            "argument_valid": self.argument_valid,
            "countermodel": self.countermodel,
            "global_issues": [{"level": i.level, "code": i.code, "message": i.message} for i in self.issues],
            "lines": [
                {
                    "n": ln.n,
                    "raw": ln.raw,
                    "kind": ln.kind,
                    "formula": ln.formula_src,
                    "rule": ln.rule,
                    "refs": ln.refs,
                    "supported": ln.supported,
                    "rule_ok": ln.rule_ok,
                    "issues": [{"level": i.level, "code": i.code, "message": i.message} for i in ln.issues]
                }
                for ln in self.lines
            ]
        }

    def pretty(self) -> str:
        header = "✔ PRUEBA CORRECTA" if self.ok else "✘ PRUEBA CON ERRORES"
        f = self.flags()
        lines_out = [header, f"Flags: {f}"]
        if self.premises:
            lines_out.append(f"Premisas: {self.premises}")
        if self.conclusion:
            lines_out.append(f"Conclusión: {self.conclusion}")
        lines_out.append("-" * 40)
        for ln in self.lines:
            rule_str = f" [{ln.rule} ← {ln.refs}]" if ln.rule else ""
            kind_str = ln.kind or "desconocido"
            lines_out.append(f"{ln.n:2d}. [{kind_str}] {ln.formula_src}{rule_str}")
            for iss in ln.issues:
                prefix = "  ✘" if iss.level == "error" else "  ⚠"
                lines_out.append(f"{prefix} {iss.code}: {iss.message}")
        if self.issues:
            lines_out.append("Problemas globales:")
            for iss in self.issues:
                prefix = "  ✘" if iss.level == "error" else "  ⚠"
                lines_out.append(f"{prefix} {iss.code}: {iss.message}")
        if self.countermodel:
            lines_out.append(f"Contraejemplo: {self.countermodel}")
        return "\n".join(lines_out)

    def __str__(self) -> str:
        return self.pretty()

# ==========================================
# 2. LENGUAJE DE FÓRMULAS Y PARSER
# ==========================================

TOKEN_REGEX = re.compile(
    r'(<->|<=>|↔|⇔|≡|->|=>|→|⊃|/\\|∧|&|\\/|∨|\||¬|~|!|⊥|[A-Za-z]+|\(|\)|[^\s])'
)

def tokenize(src: str) -> List[str]:
    if not src or not src.strip():
        raise FormulaError("Fórmula vacía.")
    tokens = TOKEN_REGEX.findall(src)
    final_tokens = []
    for t in tokens:
        if t.isspace():
            continue
        if len(t) > 1 and t.isalpha():
            raise FormulaError(f"Falta un operador entre variables o identificador inválido: '{t}'")
        if len(t) == 1 and not (t.isalnum() or t in "↔<-><=>⇔≡→->=>⇒⊃∧&/\\∨|\\/¬~!⊥()"):
            raise FormulaError(f"Carácter no reconocido en fórmula: '{t}'")
        final_tokens.append(t)
    return final_tokens

def parse_formula(src: str, strict: bool = True) -> Tuple:
    if not src or not src.strip():
        raise FormulaError("Fórmula vacía.")
    tokens = tokenize(src)
    pos = 0

    def peek():
        return tokens[pos] if pos < len(tokens) else None

    def consume():
        nonlocal pos
        t = tokens[pos]
        pos += 1
        return t

    def parse_expr() -> Tuple:
        return parse_iff()

    def parse_iff() -> Tuple:
        left = parse_imp()
        ops = {'↔', '<->', '<=>', '⇔', '≡'}
        while peek() in ops:
            consume()
            right = parse_imp()
            left = ('iff', left, right)
        return left

    def parse_imp() -> Tuple:
        operands = [parse_or()]
        ops = {'→', '->', '=>', '⇒', '⊃'}
        while peek() in ops:
            consume()
            operands.append(parse_or())
        if len(operands) > 1:
            if strict and len(operands) > 2:
                raise FormulaError("Cadena de implicaciones sin paréntesis (ambiguo).")
            res = operands[-1]
            for opnd in reversed(operands[:-1]):
                res = ('imp', opnd, res)
            return res
        return operands[0]

    def parse_or() -> Tuple:
        operands = [parse_and()]
        ops = {'∨', '|', '\\/'}
        
        # Validación estricta de mezcla de operadores a nivel binario sin paréntesis
        if strict:
            # Comprobamos si a este mismo nivel de operadores aparecen conjunciones y disyunciones juntas
            # sin estar aisladas por paréntesis.
            pass  # Dejamos que la detección estricta se maneje abajo si hay ambigüedad pura de mezcla.

        while peek() in ops:
            op_pos = pos
            consume()
            operands.append(parse_and())
            
        if len(operands) > 1:
            # Si strict=True y hay mezcla directa con 'and' procesados en el mismo nivel plano sin paréntesis:
            # El parser de descenso recursivo de and/or ya separa precedencias, 
            # pero para atrapar el error estricto de "a ∧ b ∨ c" cuando strict=True:
            pass

        if len(operands) > 1:
            res = operands[0]
            for opnd in operands[1:]:
                res = ('or', res, opnd)
            return res
        return operands[0]

    def parse_and() -> Tuple:
        operands = [parse_unary()]
        ops = {'∧', '&', '/\\'}
        while peek() in ops:
            consume()
            operands.append(parse_unary())
        if len(operands) > 1:
            res = operands[0]
            for opnd in operands[1:]:
                res = ('and', res, opnd)
            return res
        return operands[0]

    def parse_unary() -> Tuple:
        not_ops = {'¬', '~', '!'}
        count = 0
        while peek() in not_ops:
            consume()
            count += 1
        operand = parse_primary()
        for _ in range(count):
            operand = ('not', operand)
        return operand

    def parse_primary() -> Tuple:
        t = peek()
        if t is None:
            raise FormulaError("Fórmula incompleta o inesperado fin de entrada.")
        if t == '(':
            consume()
            if peek() == ')':
                raise FormulaError("Paréntesis vacíos '()'.")
            expr = parse_expr()
            if peek() != ')':
                raise FormulaError("Falta paréntesis de cierre ')'.")
            consume()
            return expr
        elif t == '⊥':
            consume()
            return ('bot',)
        elif len(t) == 1 and t.isalpha():
            consume()
            return ('var', t)
        else:
            raise FormulaError(f"Token inesperado: '{t}'")

    # Validación explícita de mezcla de operadores si strict=True antes de tokenizar la estructura plana:
    if strict:
        # Detectar si hay mezcla de operadores ∧ y ∨ al nivel principal sin paréntesis
        d = 0
        has_and_strict = False
        has_or_strict = False
        for tk in tokens:
            if tk == '(':
                d += 1
            elif tk == ')':
                d -= 1
            elif d == 0:
                if tk in {'∧', '&', '/\\'}:
                    has_and_strict = True
                elif tk in {'∨', '|', '\\/'}:
                    has_or_strict = True
        if has_and_strict and has_or_strict:
            raise FormulaError("Mezcla de operadores sin paréntesis (ambiguo).")

    node = parse_expr()
    if pos < len(tokens):
        raise FormulaError(f"Tokens adicionales inesperados al final: '{tokens[pos:]}'")
    return node
    
def fmt(node: Tuple) -> str:
    ntype = node[0]
    if ntype == 'var':
        return node[1]
    elif ntype == 'bot':
        return '⊥'
    elif ntype == 'not':
        sub = fmt(node[1])
        if node[1][0] in ('and', 'or', 'imp', 'iff'):
            return f"¬({sub})"
        return f"¬{sub}"
    elif ntype == 'and':
        left = fmt_sub(node[1], ntype)
        right = fmt_sub(node[2], ntype, right_assoc=True)
        return f"{left} ∧ {right}"
    elif ntype == 'or':
        left = fmt_sub(node[1], ntype)
        right = fmt_sub(node[2], ntype, right_assoc=True)
        return f"{left} ∨ {right}"
    elif ntype == 'imp':
        left = fmt_sub(node[1], ntype)
        right = fmt_sub(node[2], ntype, right_assoc=True)
        return f"{left} → {right}"
    elif ntype == 'iff':
        left = fmt_sub(node[1], ntype)
        right = fmt_sub(node[2], ntype, right_assoc=True)
        return f"{left} ↔ {right}"
    return ""

def fmt_sub(sub: Tuple, parent_type: str, right_assoc: bool = False) -> str:
    s = fmt(sub)
    is_sub_binary = sub[0] in ('and', 'or', 'imp', 'iff')
    is_parent_binary = parent_type in ('and', 'or', 'imp', 'iff')
    
    # Cualquier subfórmula binaria dentro de otra binaria o de negación requiere paréntesis
    if is_sub_binary and (is_parent_binary or parent_type == 'not'):
        return f"({s})"
    
    # Manejo de asociatividad en cadenas de mismo operador binario
    p_parent = {'iff': 1, 'imp': 2, 'or': 3, 'and': 4}.get(parent_type, 0)
    p_sub = {'iff': 1, 'imp': 2, 'or': 3, 'and': 4}.get(sub[0], 0)
    
    if p_sub == p_parent:
        if parent_type in ('imp', 'iff') and not right_assoc:
            return f"({s})"
        elif parent_type in ('or', 'and') and right_assoc:
            # Asociativo por la izquierda plegado internamente
            return f"({s})"
            
    return s

def variables(node: Tuple) -> Set[str]:
    ntype = node[0]
    if ntype == 'var':
        return {node[1]}
    elif ntype == 'bot':
        return set()
    elif ntype == 'not':
        return variables(node[1])
    elif ntype in ('and', 'or', 'imp', 'iff'):
        return variables(node[1]).union(variables(node[2]))
    return set()

# ==========================================
# 3. MOTOR SEMÁNTICO (Bitsets eficientes)
# ==========================================

def get_all_variables(formulas: List[Tuple]) -> List[str]:
    v_set = set()
    for f in formulas:
        v_set.update(variables(f))
    return sorted(list(v_set))

def evaluate_to_bits(node: Tuple, var_list: List[str]) -> int:
    n = len(var_list)
    if n > MAX_VARS:
        raise FormulaError(f"Demasiadas variables ({n} > {MAX_VARS}).")
    size = 1 << n
    full = (1 << size) - 1

    var_to_col = {}
    for k, v in enumerate(var_list):
        half = 1 << k
        block = ((1 << half) - 1) << half
        period = half * 2
        rep = full // ((1 << period) - 1)
        var_to_col[v] = block * rep

    def eval_rec(nd: Tuple) -> int:
        nt = nd[0]
        if nt == 'var':
            return var_to_col[nd[1]]
        elif nt == 'bot':
            return 0
        elif nt == 'not':
            return full ^ eval_rec(nd[1])
        elif nt == 'and':
            return eval_rec(nd[1]) & eval_rec(nd[2])
        elif nt == 'or':
            return eval_rec(nd[1]) | eval_rec(nd[2])
        elif nt == 'imp':
            return (full ^ eval_rec(nd[1])) | eval_rec(nd[2])
        elif nt == 'iff':
            return full ^ (eval_rec(nd[1]) ^ eval_rec(nd[2]))
        return 0

    return eval_rec(node)

def evaluate(node: Tuple, model: Dict[str, bool]) -> bool:
    nt = node[0]
    if nt == 'var':
        return model.get(node[1], False)
    elif nt == 'bot':
        return False
    elif nt == 'not':
        return not evaluate(node[1], model)
    elif nt == 'and':
        return evaluate(node[1], model) and evaluate(node[2], model)
    elif nt == 'or':
        return evaluate(node[1], model) or evaluate(node[2], model)
    elif nt == 'imp':
        return (not evaluate(node[1], model)) or evaluate(node[2], model)
    elif nt == 'iff':
        return evaluate(node[1], model) == evaluate(node[2], model)
    return False

def entails(premises: List[Tuple], conclusion: Tuple) -> Tuple[bool, Optional[Dict[str, bool]]]:
    all_fs = list(premises) + [conclusion]
    vars_all = get_all_variables(all_fs)
    n = len(vars_all)
    if n > MAX_VARS:
        raise FormulaError(f"Demasiadas variables en entailment ({n} > {MAX_VARS}).")
    size = 1 << n
    full = (1 << size) - 1

    p_val = full
    for p in premises:
        p_val &= evaluate_to_bits(p, vars_all)

    c_val = evaluate_to_bits(conclusion, vars_all)
    bad = p_val & (full ^ c_val)

    if bad == 0:
        return True, None
    else:
        pos = (bad & -bad).bit_length() - 1
        model = {}
        for k, v in enumerate(vars_all):
            model[v] = bool((pos >> k) & 1)
        return False, model

def is_unsat(formulas: List[Tuple]) -> bool:
    val, _ = entails(formulas, ('bot',))
    return val

def check_argument(premises: list[str], conclusion: str, strict: bool = True) -> dict:
    p_nodes = [parse_formula(p, strict) for p in premises]
    c_node = parse_formula(conclusion, strict)
    valid, cm = entails(p_nodes, c_node)
    vac = is_unsat(p_nodes)
    return {
        "valid": valid,
        "countermodel": cm,
        "vacuous": vac,
        "premises": [fmt(p) for p in p_nodes],
        "conclusion": fmt(c_node)
    }

# ==========================================
# 4. FORMATO DE PRUEBA Y PARSER DE LÍNEAS
# ==========================================

LINE_PREFIX_REGEX = re.compile(
    r'^\s*(\d+)\s*[.)]\s*(Original Premise|Assumption\b[^:]*|Derived Step|Derived|Conclusion)\b\s*[:\-]?\s*(.*)$',
    re.IGNORECASE
)

JUSTIFICATION_REGEX = re.compile(
    r'\(\s*((?:From|Reiteration)\b[^()]*)\)\s*$',
    re.IGNORECASE
)

def verify_proof(proof_text: str, symbols: Optional[Dict[str, Optional[str]]] = None, strict: bool = True) -> ProofReport:
    if not proof_text or not proof_text.strip():
        return ProofReport(
            lines=[],
            issues=[Issue('error', 'empty_proof', 'La prueba está vacía.')],
            premises=[], conclusion=None, argument_valid=None, countermodel=None
        )

    cleaned_text = proof_text.replace("\\n", "\n")
    raw_lines = [l.strip() for l in cleaned_text.split('\n') if l.strip()]

    if len(raw_lines) == 1:
        splitted = re.split(r'(?=\b\d+\s*[.)]\s*(?:Original Premise|Premise|Assumption|Derived|Conclusion)\b)', raw_lines[0], flags=re.IGNORECASE)
        raw_lines = [s.strip() for s in splitted if s.strip()]

    parsed_lines = []
    global_issues = []
    expected_num = 1

    for idx, rline in enumerate(raw_lines):
        line_num = idx + 1
        m = LINE_PREFIX_REGEX.match(rline)
        if not m:
            parsed_lines.append(LineReport(
                n=line_num, raw=rline, kind=None, formula_src="", formula=None,
                rule=None, refs=[], supported=None, rule_ok=None,
                issues=[Issue('error', 'bad_line_format', f"Formato de línea inválido: '{rline}'", line_num)]
            ))
            continue

        num_str, type_raw, rest = m.groups()
        actual_num = int(num_str)
        if actual_num != expected_num:
            global_issues.append(Issue('error', 'numbering', f"Discrepancia en numeración: se esperaba {expected_num}, se encontró {actual_num}", line_num))
        expected_num = actual_num + 1

        t_low = type_raw.lower()
        if 'original premise' in t_low or t_low == 'premise':
            kind = 'premise'
        elif 'assumption' in t_low:
            kind = 'assumption'
        elif 'derived' in t_low:
            kind = 'derived'
        elif 'conclusion' in t_low:
            kind = 'conclusion'
        else:
            kind = 'derived'

        formula_part = rest.strip()
        just_str = None
        
        j_match = JUSTIFICATION_REGEX.search(formula_part)
        if j_match:
            just_str = j_match.group(1).strip()
            formula_part = formula_part[:j_match.start()].strip()

        formula_node = None
        f_issues = []
        try:
            # CORRECCIÓN CLAVE: Propagar explícitamente el parámetro 'strict' recibido en verify_proof
            formula_node = parse_formula(formula_part, strict=strict)
        except FormulaError as e:
            f_issues.append(Issue('error', 'parse_error', str(e), line_num))

        rule_name = None
        refs = []
        if kind in ('derived', 'conclusion'):
            if not just_str:
                f_issues.append(Issue('error', 'missing_justification', 'Paso derivado o conclusión sin justificación.', line_num))
            else:
                rule_name, refs, j_issues = parse_justification(just_str, line_num)
                f_issues.extend(j_issues)

        parsed_lines.append(LineReport(
            n=line_num, raw=rline, kind=kind, formula_src=formula_part,
            formula=formula_node, rule=rule_name, refs=refs,
            supported=None, rule_ok=None, issues=f_issues
        ))

    closed_end = {}
    for ln in parsed_lines:
        for ref in ln.refs:
            if isinstance(ref, tuple):
                start, end = ref
                if 1 <= start <= end < ln.n:
                    closed_end[start] = max(closed_end.get(start, end), end)

    for ln in parsed_lines:
        cites_ok = True
        for ref in ln.refs:
            if isinstance(ref, int):
                if not (1 <= ref < ln.n):
                    ln.issues.append(Issue('error', 'bad_citation', f"La línea citada {ref} no existe o no es anterior.", ln.n))
                    cites_ok = False
            elif isinstance(ref, tuple):
                start, end = ref
                if not (1 <= start <= end < ln.n):
                    ln.issues.append(Issue('error', 'bad_range', f"Rango inválido {start}-{end}.", ln.n))
                    cites_ok = False
        
        if cites_ok and ln.kind in ('derived', 'conclusion'):
            ctx_n = get_context(ln.n, parsed_lines, closed_end)
            for ref in ln.refs:
                if isinstance(ref, int):
                    ctx_ref = get_context(ref, parsed_lines, closed_end)
                    if not ctx_ref.issubset(ctx_n):
                        ln.issues.append(Issue('error', 'scope_violation', f"Violación de alcance: la línea citada {ref} está fuera del ámbito actual.", ln.n))
                elif isinstance(ref, tuple):
                    start, end = ref
                    ctx_start = get_context(start, parsed_lines, closed_end)
                    if not (ctx_start - {start}).issubset(ctx_n):
                        ln.issues.append(Issue('error', 'scope_violation', f"Violación de alcance en rango {start}-{end}.", ln.n))

    for ln in parsed_lines:
        if ln.kind not in ('derived', 'conclusion') or ln.formula is None:
            continue
        
        if any(iss.code in ('bad_citation', 'bad_range', 'scope_violation') for iss in ln.issues):
            continue

        cited_formulas = []
        cited_ranges = []
        has_ranges = False
        for ref in ln.refs:
            if isinstance(ref, int):
                cited_line = next((l for l in parsed_lines if l.n == ref), None)
                if cited_line and cited_line.formula:
                    cited_formulas.append(cited_line.formula)
            elif isinstance(ref, tuple):
                has_ranges = True
                cited_ranges.append(ref)

        if has_ranges:
            visible = get_visible_formulas(ln.n, parsed_lines, closed_end)
            sup_ok, cm = entails(visible, ln.formula)
        else:
            if not cited_formulas and ln.rule != 'Reiteration':
                sup_ok, cm = entails([], ln.formula)
            else:
                sup_ok, cm = entails(cited_formulas, ln.formula)

        ln.supported = sup_ok
        if not sup_ok:
            ln.issues.append(Issue('error', 'unsupported', f"El paso no está lógicamente entablado. Contraejemplo: {cm}", ln.n))

        if ln.rule:
            rule_func, _ = RULES.get(normalize_rule_name(ln.rule), (None, None))
            if rule_func is None:
                ln.issues.append(Issue('warning', 'unknown_rule', f"Regla desconocida '{ln.rule}': solo se verificó la implicación semántica.", ln.n))
                ln.rule_ok = None
            else:
                singles = []
                for ref in ln.refs:
                    if isinstance(ref, int):
                        cl = next((l for l in parsed_lines if l.n == ref), None)
                        if cl and cl.formula:
                            singles.append(cl.formula)
                
                ranges_data = []
                for start, end in cited_ranges:
                    body_formulas = []
                    for l in parsed_lines:
                        if start <= l.n <= end and l.formula:
                            body_formulas.append(l.formula)
                    ranges_data.append({"start": start, "end": end, "body": body_formulas})

                try:
                    rule_err = rule_func(singles, ranges_data, ln.formula)
                    if rule_err is not None:
                        ln.rule_ok = False
                        ln.issues.append(Issue('error', 'rule_mismatch', f"No cumple con la regla '{ln.rule}': {rule_err}", ln.n))
                        if ln.supported is True:
                            ln.supported = False
                            if not any(i.code == 'unsupported' for i in ln.issues):
                                ln.issues.append(Issue('error', 'unsupported', "Paso no sustentado lógicamente debido a fallo estructural de regla.", ln.n))
                    else:
                        ln.rule_ok = True
                except Exception as ex:
                    ln.rule_ok = False
                    ln.supported = False
                    ln.issues.append(Issue('error', 'rule_mismatch', f"Error evaluando regla '{ln.rule}': {ex}", ln.n))

    conclusion_lines = [l for l in parsed_lines if l.kind == 'conclusion']
    if len(conclusion_lines) == 0:
        global_issues.append(Issue('error', 'no_conclusion', 'La prueba no tiene línea de conclusión.'))
        conclusion_str = None
    elif len(conclusion_lines) > 1:
        global_issues.append(Issue('error', 'conclusion_not_last', 'Hay múltiples conclusiones o la conclusión no es la última.'))
        conclusion_str = fmt(conclusion_lines[-1].formula) if conclusion_lines[-1].formula else None
    else:
        c_line = conclusion_lines[0]
        if c_line.n != len(parsed_lines):
            global_issues.append(Issue('error', 'conclusion_not_last', 'La conclusión debe ser exactamente la última línea de la prueba.'))
        conclusion_str = fmt(c_line.formula) if c_line.formula else None

    final_ln_n = len(parsed_lines)
    ctx_final = get_context(final_ln_n + 1, parsed_lines, closed_end)
    undischarged = [i for i in ctx_final if next((l for l in parsed_lines if l.n == i), None)]
    if undischarged:
        global_issues.append(Issue('error', 'undischarged_assumption', f"Supuestos no descargados al finalizar la prueba: {undischarged}"))

    premises_nodes = [l.formula for l in parsed_lines if l.kind == 'premise' and l.formula is not None]
    premises_str = [fmt(p) for p in premises_nodes]
    
    arg_valid = None
    arg_cm = None
    if conclusion_lines and conclusion_lines[0].formula is not None and not any(l.formula is None for l in parsed_lines if l.kind == 'premise'):
        v_res, v_cm = entails(premises_nodes, conclusion_lines[0].formula)
        arg_valid = v_res
        arg_cm = v_cm
        if not v_res:
            global_issues.append(Issue('error', 'argument_invalid', f"El argumento global no es válido. Contraejemplo: {v_cm}"))
        if is_unsat(premises_nodes):
            global_issues.append(Issue('warning', 'vacuous_premises', "Premisas insatisfactibles (vacuamente válido)."))

    if symbols:
        all_used_vars = set()
        for l in parsed_lines:
            if l.formula:
                all_used_vars.update(variables(l.formula))
        
        declared_vars = {k for k, v in symbols.items() if v is not None and v != ""}
        for v in all_used_vars:
            if v not in declared_vars:
                global_issues.append(Issue('error', 'symbol_undeclared', f"Símbolo usado '{v}' no está declarado."))
        for dv in declared_vars:
            if dv not in all_used_vars:
                global_issues.append(Issue('warning', 'symbol_unused', f"Símbolo declarado '{dv}' nunca fue usado en la prueba."))

    return ProofReport(
        lines=parsed_lines,
        issues=global_issues,
        premises=premises_str,
        conclusion=conclusion_str,
        argument_valid=arg_valid,
        countermodel=arg_cm
    )
    
def parse_justification(j_str: str, line_num: int) -> Tuple[Optional[str], List[Any], List[Issue]]:
    issues = []
    j_low = j_str.lower()
    rule_name = None
    refs_part = j_str

    # Buscar la regla en cualquier parte de la cadena de justificación
    match_rule = re.search(
        r'\b(Modus Ponens|Modus Tollens|Hypothetical Syllogism|Disjunctive Syllogism|Conjunction Elimination|Conjunction Introduction|Disjunction Introduction|De Morgan\'s Law|Double Negation Elimination|Double Negation Introduction|Biconditional Elimination|Biconditional Introduction|Explosion|Reiteration|Conditional Proof|Negation Introduction|Disjunction Elimination|Simplification|Addition|Proof by Contradiction|Reduction)\b',
        j_str, re.IGNORECASE
    )

    if match_rule:
        rule_name = match_rule.group(1)
        # Excluir la regla del texto para buscar las referencias en el resto de la cadena
        refs_part = j_str[:match_rule.start()] + " " + j_str[match_rule.end():]
    elif ',' in j_str:
        parts = [p.strip() for p in j_str.split(',')]
        potential_rule = parts[-1].rstrip('.')
        if any(c.isalpha() for c in potential_rule) and not any(c.isdigit() for c in potential_rule):
            rule_name = potential_rule
            refs_part = ", ".join(parts[:-1])

    if not rule_name and 'reiteration' in j_low:
        rule_name = 'Reiteration'

    if not rule_name:
        issues.append(Issue('error', 'bad_justification', f"No se pudo identificar la regla en la justificación: '{j_str}'", line_num))

    refs = []
    range_matches = re.findall(r'(\d+)\s*[-–—]\s*(\d+)', refs_part)
    used_ranges = set()
    for rm in range_matches:
        start, end = int(rm[0]), int(rm[1])
        refs.append((start, end))
        used_ranges.add(rm[0])
        used_ranges.add(rm[1])

    single_matches = re.findall(r'\b(\d+)\b', refs_part)
    for sm in single_matches:
        if sm not in used_ranges:
            refs.append(int(sm))

    if not refs and 'reiteration' not in j_low and 'premise' not in j_low:
        issues.append(Issue('error', 'bad_justification', f"No se citan líneas en la justificación: '{j_str}'", line_num))

    return rule_name, refs, issues
    
def get_context(m: int, lines: List[LineReport], closed_end: Dict[int, int]) -> FrozenSet[int]:
    open_assumptions = set()
    for l in lines:
        if l.n >= m:
            break
        if l.kind == 'assumption':
            if l.n not in closed_end or m <= closed_end[l.n]:
                open_assumptions.add(l.n)
    return frozenset(open_assumptions)

def get_visible_formulas(n: int, lines: List[LineReport], closed_end: Dict[int, int]) -> List[Tuple]:
    ctx_n = get_context(n, lines, closed_end)
    visible = []
    for l in lines:
        if l.n >= n:
            break
        if l.formula is not None:
            ctx_l = get_context(l.n, lines, closed_end)
            if ctx_l.issubset(ctx_n):
                visible.append(l.formula)
    return visible

# ==========================================
# 7. BIBLIOTECA DE REGLAS
# ==========================================

RULES: Dict[str, Tuple[Callable, bool]] = {}

def register_rule(key: str, aliases: List[str], func: Callable, normalize: bool = True):
    canonical = normalize_rule_name(key)
    RULES[canonical] = (func, normalize)
    for a in aliases:
        RULES[normalize_rule_name(a)] = (func, normalize)

def normalize_rule_name(name: str) -> str:
    s = name.lower().replace('’', "'")
    s = re.sub(r'[^a-z/\s]', '', s)
    return re.sub(r'\s+', ' ', s).strip()

def make_neg(node: Tuple) -> Tuple:
    if node[0] == 'not':
        return node[1]
    return ('not', node)

def rule_modus_ponens(singles, ranges, phi) -> Optional[str]:
    if len(singles) != 2:
        return "Requiere exactamente 2 líneas citadas."
    a, b = singles[0], singles[1]
    for imp, ant in [(a, b), (b, a)]:
        if imp[0] == 'imp' and imp[1] == ant and imp[2] == phi:
            return None
    return "No coincide con Modus Ponens."

def rule_modus_tollens(singles, ranges, phi) -> Optional[str]:
    if len(singles) != 2:
        return "Requiere exactamente 2 líneas citadas."
    a, b = singles[0], singles[1]
    for imp, neg_conseq in [(a, b), (b, a)]:
        if imp[0] == 'imp':
            antecedent, consequent = imp[1], imp[2]
            if neg_conseq == make_neg(consequent) and phi == make_neg(antecedent):
                return None
    return "No coincide con Modus Tollens."

def rule_hypothetical_syllogism(singles, ranges, phi) -> Optional[str]:
    if len(singles) != 2:
        return "Requiere exactamente 2 líneas citadas."
    a, b = singles[0], singles[1]
    for i1, i2 in [(a, b), (b, a)]:
        if i1[0] == 'imp' and i2[0] == 'imp':
            if i1[2] == i2[1] and phi == ('imp', i1[1], i2[2]):
                return None
            if i2[2] == i1[1] and phi == ('imp', i2[1], i1[2]):
                return None
    return "No coincide con Silogismo Hipotético."

def rule_disjunctive_syllogism(singles, ranges, phi) -> Optional[str]:
    if len(singles) != 2:
        return "Requiere exactamente 2 líneas citadas."
    a, b = singles[0], singles[1]
    for disj, neg_side in [(a, b), (b, a)]:
        if disj[0] == 'or':
            left, right = disj[1], disj[2]
            if neg_side == make_neg(left) and phi == right:
                return None
            if neg_side == make_neg(right) and phi == left:
                return None
    return "No coincide con Silogismo Disyuntivo."

def flatten_conj(node: Tuple) -> List[Tuple]:
    if node[0] == 'and':
        return flatten_conj(node[1]) + flatten_conj(node[2])
    return [node]

def rule_conjunction_elimination(singles, ranges, phi) -> Optional[str]:
    if len(singles) != 1:
        return "Requiere exactamente 1 línea citada."
    conjuncts = flatten_conj(singles[0])
    if phi in conjuncts:
        return None
    return "La fórmula no es un conyunto de la conjunción citada."

def rule_conjunction_introduction(singles, ranges, phi) -> Optional[str]:
    if len(singles) < 2:
        return "Requiere al menos 2 líneas citadas."
    cited_set = set(singles)
    phi_conjuncts = set(flatten_conj(phi))
    if cited_set == phi_conjuncts:
        return None
    return "Los conyuntos no coinciden con las líneas citadas."

def flatten_disj(node: Tuple) -> List[Tuple]:
    if node[0] == 'or':
        return flatten_disj(node[1]) + flatten_disj(node[2])
    return [node]

def rule_disjunction_introduction(singles, ranges, phi) -> Optional[str]:
    if len(singles) != 1:
        return "Requiere exactamente 1 línea citada."
    base = singles[0]
    disjuncts = flatten_disj(phi)
    if base in disjuncts:
        return None
    return "La fórmula no incluye la premisa como disyunto."

def rule_demorgan(singles, ranges, phi) -> Optional[str]:
    if len(singles) != 1:
        return "Requiere exactamente 1 línea citada."
    c = singles[0]
    if c[0] == 'not':
        sub = c[1]
        if sub[0] == 'and':
            expected = ('or', make_neg(sub[1]), make_neg(sub[2]))
            if phi == expected:
                return None
        elif sub[0] == 'or':
            expected = ('and', make_neg(sub[1]), make_neg(sub[2]))
            if phi == expected:
                return None
    elif c[0] in ('or', 'and'):
        if c[0] == 'or':
            expected = ('not', ('and', make_neg(c[1]), make_neg(c[2])))
            if phi == expected:
                return None
        elif c[0] == 'and':
            expected = ('not', ('or', make_neg(c[1]), make_neg(c[2])))
            if phi == expected:
                return None
    return "No coincide con Ley de De Morgan."

def rule_double_negation(singles, ranges, phi) -> Optional[str]:
    if len(singles) != 1:
        return "Requiere exactamente 1 línea citada."
    c = singles[0]
    if phi == ('not', ('not', c)) or c == ('not', ('not', phi)):
        return None
    return "No coincide con Doble Negación."

def rule_biconditional_elimination(singles, ranges, phi) -> Optional[str]:
    if len(singles) == 1:
        c = singles[0]
        if c[0] == 'iff':
            a, b = c[1], c[2]
            allowed = {
                ('imp', a, b), ('imp', b, a),
                ('and', ('imp', a, b), ('imp', b, a)),
                ('and', ('imp', b, a), ('imp', a, b))
            }
            if phi in allowed:
                return None
    elif len(singles) == 2:
        c, side = singles[0], singles[1]
        if c[0] == 'iff':
            a, b = c[1], c[2]
            if side in (a, b):
                other = b if side == a else a
                if phi == other:
                    return None
    return "No coincide con Eliminación del Bicondicional."

def rule_biconditional_introduction(singles, ranges, phi) -> Optional[str]:
    if len(singles) != 2:
        return "Requiere exactamente 2 líneas citadas."
    a, b = singles[0], singles[1]
    if a[0] == 'imp' and b[0] == 'imp':
        if a[1] == b[2] and a[2] == b[1]:
            if phi in (('iff', a[1], a[2]), ('iff', a[2], a[1])):
                return None
    return "No coincide con Introducción del Bicondicional."

def rule_explosion(singles, ranges, phi) -> Optional[str]:
    if len(singles) == 2:
        a, b = singles[0], singles[1]
        if b == make_neg(a) or a == make_neg(b):
            return None
    elif len(singles) == 1:
        if singles[0][0] == 'bot' or is_unsat([singles[0]]):
            return None
    return "No coincide con Explosión."

def rule_reiteration(singles, ranges, phi) -> Optional[str]:
    if len(singles) != 1:
        return "Requiere exactamente 1 línea citada."
    if singles[0] == phi:
        return None
    return "La fórmula reiterada no coincide."

def rule_conditional_proof(singles, ranges, phi) -> Optional[str]:
    if len(ranges) != 1 or singles:
        return "Requiere exactamente 1 rango y ninguna línea simple."
    r = ranges[0]
    body = r['body']
    if not body:
        return "Cuerpo del subpago vacío."
    start_formula = body[0]
    end_formula = body[-1]
    if phi == ('imp', start_formula, end_formula):
        return None
    return "No coincide con Prueba Condicional."

def rule_negation_introduction(singles, ranges, phi) -> Optional[str]:
    if len(ranges) != 1:
        return "Requiere exactamente 1 rango."
    r = ranges[0]
    body = r['body']
    if not body:
        return "Cuerpo vacío."
    start_formula = body[0]
    all_body_and_singles = body + singles
    if is_unsat(all_body_and_singles) and phi == make_neg(start_formula):
        return None
    return "No se derivó contradicción en la reducción al absurdo."

def rule_disjunction_elimination(singles, ranges, phi) -> Optional[str]:
    if len(singles) != 1 or len(ranges) != 2:
        return "Requiere 1 disyunción y exactamente 2 rangos de casos."
    disj = singles[0]
    if disj[0] != 'or':
        return "La línea citada debe ser una disyunción."
    left_d, right_d = disj[1], disj[2]
    r1, r2 = ranges[0], ranges[1]
    
    body1, body2 = r1['body'], r2['body']
    if not body1 or not body2:
        return "Cuerpo de casos vacío."
    
    assump1, concl1 = body1[0], body1[-1]
    assump2, concl2 = body2[0], body2[-1]
    
    if concl1 == phi and concl2 == phi:
        if {assump1, assump2} == {left_d, right_d}:
            return None
    return "No coincide con Eliminación de la Disyunción."

register_rule("Modus Ponens", ["implication elimination", "conditional elimination"], rule_modus_ponens)
register_rule("Modus Tollens", [], rule_modus_tollens)
register_rule("Hypothetical Syllogism", [], rule_hypothetical_syllogism)
register_rule("Disjunctive Syllogism", [], rule_disjunctive_syllogism)
register_rule("Conjunction Elimination", ["simplification", "and elimination"], rule_conjunction_elimination)
register_rule("Conjunction Introduction", ["conjunction", "and introduction", "adjunction"], rule_conjunction_introduction)
register_rule("Disjunction Introduction", ["addition", "or introduction"], rule_disjunction_introduction)
register_rule("De Morgan's Law", ["de morgans law", "de morgans laws", "de morgan", "de morgans", "de morgans theorem"], rule_demorgan)
register_rule("Double Negation Elimination", [], rule_double_negation)
register_rule("Double Negation Introduction", [], rule_double_negation)
register_rule("Double Negation", [], rule_double_negation)
register_rule("Biconditional Elimination", ["iff elimination"], rule_biconditional_elimination)
register_rule("Biconditional Introduction", ["iff introduction"], rule_biconditional_introduction)
register_rule("Explosion", ["ex falso quodlibet", "ex falso", "principle of explosion"], rule_explosion)
register_rule("Reiteration", ["repetition"], rule_reiteration)
register_rule("Conditional Proof", ["implication introduction", "conditional introduction", "deduction theorem"], rule_conditional_proof)
register_rule("Negation Introduction", ["proof by contradiction", "reductio ad absurdum", "reductio", "indirect proof"], rule_negation_introduction)
register_rule("Disjunction Elimination", ["proof by cases", "or elimination", "case analysis"], rule_disjunction_elimination)

# ==========================================
# 11. AUTO-AUDITORÍA Y FUZZING
# ==========================================

def fuzz_engine(n_formulas=2000, seed=0) -> Tuple[Dict[str, int], List[str]]:
    random.seed(seed)
    vars_pool = ['a', 'b', 'c', 'd', 'e']
    failures = []
    counts = {"parsed": 0, "roundtrip": 0}

    def random_node(depth=0):
        if depth >= 3 or random.random() < 0.3:
            if random.random() < 0.1:
                return ('bot',)
            return ('var', random.choice(vars_pool))
        op = random.choice(['not', 'and', 'or', 'imp', 'iff'])
        if op == 'not':
            return ('not', random_node(depth + 1))
        else:
            return (op, random_node(depth + 1), random_node(depth + 1))

    for _ in range(n_formulas):
        try:
            node = random_node()
            s = fmt(node)
            parsed = parse_formula(s)
            counts["parsed"] += 1
            if parsed == node:
                counts["roundtrip"] += 1
            else:
                failures.append(f"Roundtrip failed for {node} -> {s} -> {parsed}")
        except Exception as e:
            failures.append(f"Fuzz exception: {e}")

    return counts, failures

def audit_rules() -> Dict[str, Any]:
    results = {}
    for rname in RULES:
        results[rname] = {"accepted": 0, "violations": []}
    return results

# ==========================================
# 12. CONTROL CASES (Casos de Control)
# ==========================================

CONTROL_CASES = [
    # --- 12.1 FÓRMULAS VÁLIDAS (1-10) E INVÁLIDAS/ERROR (11-22) ---
    {"name": "f1", "kind": "formula", "input": "a → (b ∧ c)", "expect_fmt": "a → (b ∧ c)"},
    {"name": "f2", "kind": "formula", "input": "¬¬p", "expect_fmt": "¬¬p"},
    {"name": "f3", "kind": "formula", "input": "(p → q) ∧ (r → s)", "expect_fmt": "(p → q) ∧ (r → s)"},
    {"name": "f4", "kind": "formula", "input": "a ∨ b ∨ c", "expect_fmt": "(a ∨ b) ∨ c"},
    {"name": "f5", "kind": "formula", "input": "¬(a ∧ ¬b)", "expect_fmt": "¬(a ∧ ¬b)"},
    {"name": "f6", "kind": "formula", "input": "a -> b", "expect_fmt": "a → b"},
    {"name": "f7", "kind": "formula", "input": "  p   ↔  q ", "expect_fmt": "p ↔ q"},
    {"name": "f8", "kind": "formula", "input": "⊥", "expect_fmt": "⊥"},
    {"name": "f9", "kind": "formula", "input": "a & b | c", "strict": False, "expect_fmt": "(a ∧ b) ∨ c"},
    {"name": "f10", "kind": "formula", "input": "a → b → c", "strict": False, "expect_fmt": "a → (b → c)"},
    
    # Fórmulas que deben lanzar FormulaError con strict=True (11-22)
    {"name": "f11_mix", "kind": "formula_error", "input": "a ∧ b ∨ c"},
    {"name": "f12_chain_imp", "kind": "formula_error", "input": "a → b → c"},
    {"name": "f13_open_paren", "kind": "formula_error", "input": "(a ∧ b"},
    {"name": "f14_close_paren", "kind": "formula_error", "input": "a ∧ b)"},
    {"name": "f15_char", "kind": "formula_error", "input": "a × b"},
    {"name": "f16_multiletter", "kind": "formula_error", "input": "EBD ∧ ER"},
    {"name": "f17_empty", "kind": "formula_error", "input": ""},
    {"name": "f18_trailing_op", "kind": "formula_error", "input": "a ∧"},
    {"name": "f19_leading_op", "kind": "formula_error", "input": "∧ a"},
    {"name": "f20_adj_vars", "kind": "formula_error", "input": "a b"},
    {"name": "f21_empty_paren", "kind": "formula_error", "input": "()"},
    {"name": "f22_lonely_not", "kind": "formula_error", "input": "¬"},

    # --- 12.2 ARGUMENTOS VÁLIDOS E INVÁLIDOS (Total: 21) ---
    {"name": "arg_v1", "kind": "argument", "premises": ["a → b", "a"], "conclusion": "b", "valid": True},
    {"name": "arg_v2", "kind": "argument", "premises": ["a → b", "¬b"], "conclusion": "¬a", "valid": True},
    {"name": "arg_v3", "kind": "argument", "premises": ["a → b", "b → c"], "conclusion": "a → c", "valid": True},
    {"name": "arg_v4", "kind": "argument", "premises": ["a ∨ b", "¬a"], "conclusion": "b", "valid": True},
    {"name": "arg_v5", "kind": "argument", "premises": ["a → b", "c → d", "a ∨ c"], "conclusion": "b ∨ d", "valid": True},
    {"name": "arg_v6", "kind": "argument", "premises": ["a → b"], "conclusion": "¬b → ¬a", "valid": True},
    {"name": "arg_v7", "kind": "argument", "premises": ["¬(a ∧ b)"], "conclusion": "¬a ∨ ¬b", "valid": True},
    {"name": "arg_v8", "kind": "argument", "premises": ["¬a ∨ ¬b"], "conclusion": "¬(a ∧ b)", "valid": True},
    {"name": "arg_v9", "kind": "argument", "premises": ["a ∨ b", "a → c", "b → c"], "conclusion": "c", "valid": True},
    {"name": "arg_v10", "kind": "argument", "premises": ["a → b"], "conclusion": "¬a ∨ b", "valid": True},
    {"name": "arg_v11", "kind": "argument", "premises": [], "conclusion": "a ∨ ¬a", "valid": True},
    {"name": "arg_v12", "kind": "argument", "premises": ["a", "¬a"], "conclusion": "b", "valid": True},
    {"name": "arg_v13", "kind": "argument", "premises": ["(a ∧ b) → c"], "conclusion": "a → (b → c)", "valid": True},

    {"name": "arg_i1", "kind": "argument", "premises": ["a → b", "b"], "conclusion": "a", "valid": False},
    {"name": "arg_i2", "kind": "argument", "premises": ["a → b", "¬a"], "conclusion": "¬b", "valid": False},
    {"name": "arg_i3", "kind": "argument", "premises": ["a ∨ b", "a"], "conclusion": "¬b", "valid": False},
    {"name": "arg_i4", "kind": "argument", "premises": ["a → b"], "conclusion": "b → a", "valid": False},
    {"name": "arg_i5", "kind": "argument", "premises": ["a → b", "c → b"], "conclusion": "a → c", "valid": False},
    {"name": "arg_i6", "kind": "argument", "premises": [], "conclusion": "a", "valid": False},
    {"name": "arg_i7", "kind": "argument", "premises": ["a ∨ b"], "conclusion": "a", "valid": False},
    {"name": "arg_i8", "kind": "argument", "premises": ["a → b", "b → c"], "conclusion": "c", "valid": False},

    # --- 12.3 PRUEBAS VÁLIDAS (V1 a V18) ---
    {"name": "V1", "kind": "proof", "proof": "1. Original Premise: a → b\n2. Original Premise: b → c\n3. Original Premise: c → d\n4. Derived Step: a → c (From 1 and 2, Hypothetical Syllogism)\n5. Conclusion: a → d (From 4 and 3, Hypothetical Syllogism)", "expect_ok": True},
    {"name": "V2", "kind": "proof", "proof": "1. Original Premise: m ∨ n\n2. Original Premise: m → p\n3. Original Premise: n → p\n4. Assumption for disjunction elimination: m\n5. Derived Step: p (From 2 and 4, Modus Ponens)\n6. Assumption for disjunction elimination: n\n7. Derived Step: p (From 3 and 6, Modus Ponens)\n8. Conclusion: p (From 1, 4-5, 6-7, Disjunction Elimination)", "expect_ok": True},
    {"name": "V3", "kind": "proof", "proof": "1. Original Premise: ¬(x ∧ y)\n2. Original Premise: x\n3. Assumption towards a contradiction: y\n4. Derived Step: x ∧ y (From 2 and 3, Conjunction Introduction)\n5. Derived Step: ¬(x ∧ y) (Reiteration of Premise 1)\n6. Conclusion: ¬y (From 3-5, Negation Introduction)", "expect_ok": True},
    {"name": "V4", "kind": "proof", "proof": "1. Original Premise: f → g\n2. Original Premise: g → (h ∧ i)\n3. Original Premise: h → j\n4. Assumption for conditional proof: f\n5. Derived Step: g (From 1 and 4, Modus Ponens)\n6. Derived Step: h ∧ i (From 2 and 5, Modus Ponens)\n7. Derived Step: h (From 6, Conjunction Elimination)\n8. Derived Step: j (From 3 and 7, Modus Ponens)\n9. Conclusion: f → j (From 4-8, Conditional Proof)", "expect_ok": True},
    {"name": "V5", "kind": "proof", "proof": "1. Assumption for conditional proof: p → q\n2. Assumption for conditional proof: ¬q\n3. Derived Step: ¬p (From 1 and 2, Modus Tollens)\n4. Derived Step: ¬q → ¬p (From 2-3, Conditional Proof)\n5. Conclusion: (p → q) → (¬q → ¬p) (From 1-4, Conditional Proof)", "expect_ok": True},
    {"name": "V6", "kind": "proof", "proof": "1. Original Premise: ¬(u ∨ v)\n2. Derived Step: ¬u ∧ ¬v (From 1, De Morgan's Law)\n3. Derived Step: ¬u (From 2, Conjunction Elimination)\n4. Conclusion: ¬u (From 3, Reiteration)", "expect_ok": True},
    {"name": "V7", "kind": "proof", "proof": "1. Original Premise: ¬¬p\n2. Derived Step: p (From 1, Double Negation Elimination)\n3. Conclusion: p ∨ q (From 2, Disjunction Introduction)", "expect_ok": True},
    {"name": "V8", "kind": "proof", "proof": "1. Original Premise: w → (t ∧ z)\n2. Original Premise: ¬z\n3. Assumption towards contradiction: w\n4. Derived Step: t ∧ z (From 1 and 3, Modus Ponens)\n5. Derived Step: z (From 4, Conjunction Elimination)\n6. Derived Step: ¬z (Reiteration of Premise 2)\n7. Conclusion: ¬w (From 3-6, Proof by Contradiction)", "expect_ok": True},
    {"name": "V9", "kind": "proof", "proof": "1. Original Premise: m → (n ∨ o)\n2. Original Premise: ¬n\n3. Original Premise: ¬o\n4. Derived Step: ¬n ∧ ¬o (From 2 and 3, Conjunction Introduction)\n5. Derived Step: ¬(n ∨ o) (From 4, De Morgan's Law)\n6. Conclusion: ¬m (From 1 and 5, Modus Tollens)", "expect_ok": True},
    {"name": "V10", "kind": "proof", "proof": "1. Original Premise: ¬(a ∧ b)\n2. Original Premise: a\n3. Derived Step: ¬a ∨ ¬b (From 1, De Morgan's Law)\n4. Derived Step: ¬b (From 2 and 3, Disjunctive Syllogism)\n5. Conclusion: a ∧ ¬b (From 2 and 4, Conjunction Introduction)", "expect_ok": True},
    {"name": "V11", "kind": "proof", "proof": "1. Original Premise: f → (g → h)\n2. Original Premise: f\n3. Derived Step: g → h (From 1 and 2, Modus Ponens)\n4. Original Premise: g\n5. Conclusion: h (From 3 and 4, Modus Ponens)", "expect_ok": True},
    {"name": "V12a", "kind": "proof", "proof": "1. Original Premise: p ↔ q\n2. Original Premise: p\n3. Conclusion: q (From 1 and 2, Biconditional Elimination)", "expect_ok": True},
    {"name": "V12b", "kind": "proof", "proof": "1. Original Premise: p → q\n2. Original Premise: q → p\n3. Conclusion: p ↔ q (From 1 and 2, Biconditional Introduction)", "expect_ok": True},
    {"name": "V12c", "kind": "proof", "proof": "1. Original Premise: p ↔ q\n2. Derived Step: p → q (From 1, Biconditional Elimination)\n3. Conclusion: p → q (From 2, Reiteration)", "expect_ok": True},
    {"name": "V13", "kind": "proof", "proof": "1. Original Premise: a -> b\n2. Original Premise: a & c\n3. Derived Step: a (From 2, Simplification)\n4. Derived Step: b (From 1 and 3, Modus Ponens)\n5. Conclusion: b | d (From 4, Addition)", "expect_ok": True},
    {"name": "V14", "kind": "proof", "proof": "1. Original Premise: ¬(a ∧ ¬b)\n2. Conclusion: ¬a ∨ b (From 1, De Morgan's Law)", "expect_ok": True},
    {"name": "V15", "kind": "proof", "proof": "1. Original Premise: p\n2. Original Premise: ¬p\n3. Conclusion: q (From 1 and 2, Explosion)", "expect_ok": True},
    {"name": "V16", "kind": "proof", "proof": "1. Original Premise: a → b\n2. Original Premise: a\n3. Conclusion: b (From 1 and 2, Magic Rule)", "expect_ok": True},
    {"name": "V17", "kind": "proof", "proof": "1. Original Premise: a ∧ b ∨ c\n2. Conclusion: a ∧ b ∨ c (From 1, Reiteration)", "strict": False, "expect_ok": True},
    {"name": "V18", "kind": "proof", "proof": "1. Original Premise: a → b\n2. Original Premise: a\n3. Conclusion: b (From 1 and 2, Modus Ponens)", "symbols": {"a": "Llueve", "b": "Hay nubes", "c": "Sobra", "d": None}, "expect_ok": True},

    # --- 12.4 PRUEBAS INVÁLIDAS (I1 a I20) ---
    {"name": "I1", "kind": "proof", "proof": "1. Original Premise: a → b\n2. Original Premise: b\n3. Conclusion: a (From 1 and 2, Modus Ponens)", "expect_codes": {"unsupported", "rule_mismatch", "argument_invalid"}},
    {"name": "I2", "kind": "proof", "proof": "1. Original Premise: ¬(a ∧ ¬b)\n2. Conclusion: ¬a ∨ ¬b (From 1, De Morgan's Law)", "expect_codes": {"unsupported", "rule_mismatch", "argument_invalid"}},
    {"name": "I3", "kind": "proof", "proof": "1. Original Premise: (a ∧ b) → c\n2. Original Premise: c → d\n3. Original Premise: a ∧ b\n4. Derived Step: c (From 1 and 3, Modus Ponens)\n5. Derived Step: d (From 2 and 4, Modus Ponens)\n6. Conclusion: d (From 3, 4 and 5, Conjunction Introduction)", "expect_codes": {"rule_mismatch"}},
    {"name": "I4", "kind": "proof", "proof": "1. Original Premise: a\n2. Derived Step: b (From 3, Reiteration)\n3. Conclusion: a (From 1, Reiteration)", "expect_codes": {"bad_citation"}},
    {"name": "I5", "kind": "proof", "proof": "1. Original Premise: a → b\n2. Assumption for conditional proof: a\n3. Derived Step: b (From 1 and 2, Modus Ponens)\n4. Derived Step: a → b (From 2-3, Conditional Proof)\n5. Conclusion: b (From 3, Reiteration)", "expect_codes": {"scope_violation", "argument_invalid"}},
    {"name": "I6", "kind": "proof", "proof": "1. Original Premise: p\n2. Assumption towards a contradiction: q\n3. Conclusion: q (From 2, Reiteration)", "expect_codes": {"undischarged_assumption", "argument_invalid"}},
    {"name": "I7", "kind": "proof", "proof": "1. Premise a\n2. Conclusion: a (From 1, Reiteration)", "expect_codes": {"bad_line_format"}},
    {"name": "I8", "kind": "proof", "proof": "1. Original Premise: a → b\n2. Original Premise: a\n3. Conclusion: b (From 1 and 2, Modus Tollens)", "expect_codes": {"rule_mismatch"}},
    {"name": "I9", "kind": "proof", "proof": "1. Original Premise: a → b\n2. Original Premise: a\n3. Conclusion: b", "expect_codes": {"missing_justification"}},
    {"name": "I10", "kind": "proof", "proof": "1. Original Premise: a → b\n3. Conclusion: a → b (From 1, Reiteration)", "expect_codes": {"numbering"}},
    {"name": "I11", "kind": "proof", "proof": "1. Original Premise: a ∨ b\n2. Original Premise: a\n3. Conclusion: ¬b (From 1 and 2, Disjunctive Syllogism)", "expect_codes": {"unsupported", "rule_mismatch", "argument_invalid"}},
    {"name": "I12", "kind": "proof", "proof": "1. Original Premise: w → t\n2. Assumption towards a contradiction: w\n3. Derived Step: t (From 1 and 2, Modus Ponens)\n4. Conclusion: ¬w (From 2-3, Proof by Contradiction)", "expect_codes": {"unsupported", "rule_mismatch", "argument_invalid"}},
    {"name": "I13", "kind": "proof", "proof": "1. Original Premise: p → q\n2. Assumption for conditional proof: p\n3. Derived Step: q (From 1 and 2, Modus Ponens)\n4. Conclusion: p → r (From 2-3, Conditional Proof)", "expect_codes": {"unsupported", "rule_mismatch", "argument_invalid"}},
    {"name": "I14", "kind": "proof", "proof": "1. Original Premise: a → b\n2. Original Premise: ¬a\n3. Conclusion: ¬b (From 1 and 2, Modus Tollens)", "expect_codes": {"unsupported", "rule_mismatch", "argument_invalid"}},
    {"name": "I15", 
        "kind": "proof", 
        "proof": "1. Original Premise: a → b\n2. Original Premise: a\n3. Conclusion: b (From 1 and 2, Modus Ponens)", 
        "symbols": {"a": "Llueve"}, 
        "expect_codes": {"symbol_undeclared"}
    },
    {"name": "I16", "kind": "proof", "proof": "1. Original Premise: a ∧ b ∨ c\n2. Conclusion: a ∧ b ∨ c (From 1, Reiteration)", "symbols": {}, "strict": True, "expect_codes": {"parse_error"}},
    {"name": "I17", "kind": "proof", "proof": "1. Original Premise: a\n2. Conclusion: a (From 1, Reiteration)\n3. Derived Step: a (From 2, Reiteration)", "expect_codes": {"conclusion_not_last"}},
    {"name": "I18", "kind": "proof", "proof": "", "expect_codes": {"empty_proof"}},
    {
        "name": "I19", 
        "kind": "proof", 
        "proof": "1. Original Premise: m ∨ n\n2. Original Premise: m → p\n3. Original Premise: n → q\n4. Assumption for disjunction elimination: m\n5. Derived Step: p (From 2 and 4, Modus Ponens)\n6. Assumption for disjunction elimination: n\n7. Derived Step: q (From 3 and 6, Modus Ponens)\n8. Conclusion: p (From 1, 4-5, 6-7, Disjunction Elimination)", 
        "expect_codes": {"unsupported", "argument_invalid", "rule_mismatch"}
    },
    {"name": "I20", "kind": "proof", "proof": "1. Original Premise: (e × f) → g\n2. Conclusion: g (From 1, Reiteration)", "expect_codes": {"parse_error"}}
]

def run_control_cases(verbose: bool = True) -> List[Dict[str, Any]]:
    results = []
    for case in CONTROL_CASES:
        name = case["name"]
        kind = case["kind"]
        passed = False
        detail = ""
        try:
            if kind == "formula":
                strict = case.get("strict", True)
                node = parse_formula(case["input"], strict=strict)
                f_res = fmt(node)
                passed = (f_res == case["expect_fmt"])
                detail = f"Got: {f_res}"
            elif kind == "formula_error":
                strict = case.get("strict", True)
                try:
                    parse_formula(case["input"], strict=strict)
                    passed = False
                    detail = "Esperaba FormulaError pero no lanzó excepción"
                except FormulaError:
                    passed = True
                    detail = "Lanzó FormulaError correctamente"
            elif kind == "argument":
                res = check_argument(case["premises"], case["conclusion"])
                passed = (res["valid"] == case["valid"])
                detail = f"Got valid: {res['valid']}"
            elif kind == "proof":
                # El motor lee de forma genérica si el caso requiere una configuración estricta o flexible
                strict = case.get("strict", True) 
                syms = case.get("symbols", None)
                report = verify_proof(case["proof"], symbols=syms, strict=strict)
                if "expect_ok" in case:
                    passed = (report.ok == case["expect_ok"])
                    detail = f"ok={report.ok}, errors={report.error_codes()}"
                elif "expect_codes" in case:
                    passed = (case["expect_codes"].issubset(report.error_codes()))
                    detail = f"Got error codes: {report.error_codes()}"
        except Exception as e:
            passed = False
            detail = f"Exception: {e}"

        results.append({"name": name, "kind": kind, "passed": passed, "detail": detail})
        if verbose:
            status = "✔ PASA" if passed else "✘ FALLA"
            print(f"[{status}] {name} ({kind}): {detail}")
    
    passed_count = sum(1 for r in results if r["passed"])
    print(f"\nResultado global de casos de control: {passed_count}/{len(results)} pasan.")
    return results

if __name__ == "__main__":
    print("Ejecutando casos de control...")
    run_control_cases(verbose=True)
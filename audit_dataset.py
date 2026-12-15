import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

VALID_TASKS = {"formalize", "prove", "end2end"}
VALID_ROLES = {"system", "user", "assistant"}


def extract_json_payload(text: str):
    """Intenta parsear el contenido del assistant directamente o dentro de un bloque ```json."""
    if not isinstance(text, str) or not text.strip():
        return None, "El contenido del assistant está vacío o no es texto."

    raw = text.strip()
    fenced = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", raw, flags=re.IGNORECASE)
    candidate = fenced.group(1).strip() if fenced else raw

    try:
        return json.loads(candidate), None
    except json.JSONDecodeError as exc:
        return None, f"JSON inválido en respuesta del assistant: {exc}"


def validate_record(record: dict, line_no: int) -> list[str]:
    errors = []

    # 1. Campos top-level básicos
    for field in ("id", "task", "messages"):
        if field not in record:
            errors.append(f"Falta el campo obligatorio '{field}'.")

    task = record.get("task")
    if task is not None and task not in VALID_TASKS:
        errors.append(f"Tarea desconocida '{task}' (esperadas: {sorted(VALID_TASKS)}).")

    split = record.get("split")
    if split is not None and (not isinstance(split, str) or not split.strip()):
        errors.append("El campo 'split' está vacío o mal formado.")

    # 2. Estructura de messages
    messages = record.get("messages")
    if not isinstance(messages, list) or len(messages) < 2:
        errors.append("'messages' debe ser una lista con al menos 2 turnos.")
        return errors

    for idx, msg in enumerate(messages):
        if not isinstance(msg, dict):
            errors.append(f"messages[{idx}] no es un objeto JSON.")
            continue
        role = msg.get("role")
        content = msg.get("content")
        if role not in VALID_ROLES:
            errors.append(f"messages[{idx}] tiene un rol inválido: '{role}'.")
        if not isinstance(content, str) or not content.strip():
            errors.append(f"messages[{idx}] tiene 'content' vacío o no textual.")

    last_msg = messages[-1]
    if last_msg.get("role") != "assistant":
        errors.append("El último mensaje no pertenece al rol 'assistant'.")
        return errors

    assistant_content = last_msg.get("content", "")

    # Detección simple de posible truncamiento al final del texto
    stripped = assistant_content.rstrip()
    if stripped and stripped[-1] not in ".!?\"'}]`":
        errors.append(
            f"Posible salida truncada (termina en '{stripped[-20:]}')."
        )

    # 3. Validaciones específicas por tarea
    if task in {"formalize", "end2end"}:
        payload, json_err = extract_json_payload(assistant_content)
        if json_err:
            errors.append(json_err)
        elif not isinstance(payload, dict):
            errors.append("El JSON del assistant debe ser un objeto (dict) en su raíz.")
        else:
            if task == "formalize":
                if not any(k in payload for k in ("variables", "premises", "conclusion", "formula", "formulas")):
                    errors.append(
                        f"JSON de 'formalize' sin claves lógicas esperadas (claves actuales: {list(payload.keys())})."
                    )
            elif task == "end2end":
                has_validity = any(k in payload for k in ("valid_claim", "valid", "is_valid"))
                has_proof_or_map = any(
                    k in payload for k in ("proof", "steps", "variables", "mapping", "premises")
                )
                if not (has_validity or has_proof_or_map):
                    errors.append(
                        f"JSON de 'end2end' incompleto o sin campos esperados (claves actuales: {list(payload.keys())})."
                    )

    elif task == "prove":
        # Acepta tanto texto estructurado con pasos/falacia como JSON si el formato varía
        lower = assistant_content.lower()
        has_proof_markers = any(
            token in lower
            for token in (
                "modus ponens",
                "modus tollens",
                "hypothetical syllogism",
                "disjunction elimination",
                "negation introduction",
                "de morgan",
                "conditional proof",
                "valid",
                "invalid",
                "fallacy",
                "converse",
                "inverse",
                "countermodel",
                "contramodelo",
                "paso",
                "step",
            )
        )
        if not has_proof_markers:
            errors.append(
                "Salida de 'prove' sin indicadores reconocibles de demostración, validez, contramodelo o falacia."
            )

    return errors


def audit_files(file_paths: list[Path]) -> dict:
    total_records = 0
    invalid_records = 0
    stats_by_task = defaultdict(lambda: {"total": 0, "ok": 0, "bad": 0})
    stats_by_split = defaultdict(lambda: {"total": 0, "ok": 0, "bad": 0})
    error_reasons = Counter()
    seen_ids = {}
    bad_entries = []

    for path in file_paths:
        with path.open("r", encoding="utf-8") as fh:
            for line_no, line in enumerate(fh, start=1):
                raw_line = line.strip()
                if not raw_line:
                    continue

                total_records += 1
                entry_ref = f"{path.name}:L{line_no}"

                try:
                    record = json.loads(raw_line)
                except json.JSONDecodeError as exc:
                    invalid_records += 1
                    reason = f"Línea JSONL malformada: {exc}"
                    error_reasons[reason] += 1
                    bad_entries.append({
                        "ref": entry_ref,
                        "id": None,
                        "task": "unknown",
                        "split": "unknown",
                        "errors": [reason],
                    })
                    stats_by_task["unknown"]["total"] += 1
                    stats_by_task["unknown"]["bad"] += 1
                    stats_by_split["unknown"]["total"] += 1
                    stats_by_split["unknown"]["bad"] += 1
                    continue

                if not isinstance(record, dict):
                    invalid_records += 1
                    reason = "La línea JSONL no representa un objeto JSON."
                    error_reasons[reason] += 1
                    bad_entries.append({
                        "ref": entry_ref,
                        "id": None,
                        "task": "unknown",
                        "split": "unknown",
                        "errors": [reason],
                    })
                    continue

                rec_id = record.get("id")
                task = record.get("task") if record.get("task") in VALID_TASKS else "other"
                split = record.get("split") if isinstance(record.get("split"), str) and record.get("split").strip() else "unspecified"

                errors = validate_record(record, line_no)

                if rec_id is not None:
                    if rec_id in seen_ids:
                        errors.append(f"ID duplicado '{rec_id}' (visto antes en {seen_ids[rec_id]}).")
                    else:
                        seen_ids[rec_id] = entry_ref

                stats_by_task[task]["total"] += 1
                stats_by_split[split]["total"] += 1

                if errors:
                    invalid_records += 1
                    stats_by_task[task]["bad"] += 1
                    stats_by_split[split]["bad"] += 1
                    for err in errors:
                        # Normalizamos mensajes con valores variables para agrupar estadísticas
                        bucket = re.sub(r"'.*?'", "'...'", err)
                        error_reasons[bucket] += 1
                    bad_entries.append({
                        "ref": entry_ref,
                        "id": rec_id,
                        "task": task,
                        "split": split,
                        "errors": errors,
                    })
                else:
                    stats_by_task[task]["ok"] += 1
                    stats_by_split[split]["ok"] += 1

    valid_records = total_records - invalid_records
    verdict = "APTO PARA ENTRENAR" if total_records > 0 and invalid_records == 0 else "NO APTO PARA ENTRENAR"

    return {
        "verdict": verdict,
        "total_records": total_records,
        "valid_records": valid_records,
        "invalid_records": invalid_records,
        "stats_by_task": dict(stats_by_task),
        "stats_by_split": dict(stats_by_split),
        "error_reasons": dict(error_reasons.most_common()),
        "bad_entries": bad_entries,
    }


def main():
    parser = argparse.ArgumentParser(description="Audita archivos JSONL de razonamiento lógico.")
    parser.add_argument("files", nargs="+", help="Rutas a uno o más archivos .jsonl")
    parser.add_argument("--report", help="Ruta opcional para guardar el reporte completo en JSON")
    args = parser.parse_args()

    paths = [Path(f) for f in args.files]
    report = audit_files(paths)

    print(f"VEREDICTO: {report['verdict']}")
    print(
        f"Total: {report['total_records']} | "
        f"Válidos: {report['valid_records']} | "
        f"Con errores: {report['invalid_records']}\n"
    )

    print("--- Estadísticas por tarea ---")
    for task, s in report["stats_by_task"].items():
        print(f"  {task}: total={s['total']}, ok={s['ok']}, con_error={s['bad']}")

    print("\n--- Estadísticas por split ---")
    for split, s in report["stats_by_split"].items():
        print(f"  {split}: total={s['total']}, ok={s['ok']}, con_error={s['bad']}")

    if report["error_reasons"]:
        print("\n--- Resumen de motivos de error ---")
        for reason, count in report["error_reasons"].items():
            print(f"  [{count}] {reason}")

    if report["bad_entries"]:
        print("\n--- Detalle de entradas con errores ---")
        for item in report["bad_entries"]:
            print(f"* {item['ref']} | id={item['id']} | task={item['task']} | split={item['split']}")
            for err in item["errors"]:
                print(f"    - {err}")

    if args.report:
        Path(args.report).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nReporte guardado en: {args.report}")


if __name__ == "__main__":
    main()
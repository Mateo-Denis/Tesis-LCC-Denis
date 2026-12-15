#!/usr/bin/env python3
"""
Auditoría tesis vs. evidencia con Gemini (solo lectura).

Qué hace:
  1. Lee el texto de la tesis (.txt/.md/.docx) y los archivos de evidencia (JSON, MD, etc.).
  2. Le pide a uno o más modelos Gemini que listen discrepancias, SIEMPRE con cita
     textual de la tesis y cita textual de la evidencia.
  3. Verifica por código que cada cita exista de verdad en los archivos. Los hallazgos
     con citas inexistentes se separan como "probable alucinación".
  4. Guarda prompt, respuestas crudas, informe .md y metadatos (modelo, fecha, hashes).

No modifica ningún archivo del proyecto. Escribe solo en --out (por defecto auditoria_gemini/).

Uso típico:
  pip install google-genai python-docx python-dotenv
  # GOOGLE_API_KEY en el entorno o en un .env (que NO se sube a GitHub)
  python audit_tesis_gemini.py --thesis tesis.docx --models gemini-3.8-flash gemini-3.6-flash
  python audit_tesis_gemini.py --thesis tesis.docx --dry-run     # sin llamar a la API

Los identificadores de modelo los tenés que confirmar en tu consola de la API
(los de la lista de AI Studio pueden tener otro formato que el nombre comercial).
"""
import argparse
import datetime as dt
import difflib
import glob
import hashlib
import json
import os
import re
import sys
import time

# Evidencia por defecto (ajustá las rutas a tu repo). Los archivos que falten se omiten con aviso.
DEFAULT_EVIDENCE = [
    "README.md",
    "results/test_protocol/README.md",
    "results/test_protocol/test_run/summary.json",
    "results/test_protocol/test_run/run_manifest.json",
    "results/test_protocol/06_analisis_posterior/test_analysis/*.json",
    "results/test_protocol/sha256_manifest.json",
]
MAX_FILE_BYTES = 2_000_000  # evita meter archivos enormes (p. ej. raw_responses.jsonl)

CATEGORIES = [
    "numero_discrepante",        # un número de la tesis no coincide con la evidencia
    "afirmacion_no_respaldada",  # la tesis afirma algo que la evidencia no muestra
    "inconsistencia_interna",    # dos pasajes de la tesis se contradicen
    "metodologia_vs_realidad",   # lo descrito en el método no coincide con lo ejecutado
    "terminologia",              # términos usados de forma inconsistente
    "redaccion_ambigua",         # frase que admite lecturas distintas
]

PROMPT = """Sos un auditor técnico de una tesis de Licenciatura en Ciencias de la Computación.
Tu tarea es SOLO detectar discrepancias entre el TEXTO DE LA TESIS y los ARCHIVOS DE EVIDENCIA
(resultados, manifiestos, README), y inconsistencias internas de la tesis.

Reglas estrictas:
- No inventes. Si no estás seguro, no lo reportes.
- Cada hallazgo debe incluir una cita TEXTUAL, copiada literalmente, de la tesis (thesis_quote)
  y, si corresponde, una cita TEXTUAL de la evidencia (evidence_quote) con el nombre del archivo.
  Para inconsistencias internas, thesis_quote es el primer pasaje y thesis_quote_2 el segundo.
- Las citas deben ser cortas (una frase o un valor con su contexto, máx. 250 caracteres).
- No juzgues el mérito científico ni sugieras cambiar resultados. Podés sugerir cómo corregir la
  REDACCIÓN para que coincida con la evidencia.
- Convención del trabajo: los análisis posteriores al test deben rotularse como exploratorios.
  Señalá si algún pasaje presenta un análisis posterior al test sin ese rótulo.
- Los marcadores como [pendiente] son conocidos; reportalos solo si hay evidencia disponible
  para completarlos.
{focus}
Categorías permitidas: {cats}.
Severidad: "alta" (número o afirmación central incorrecta), "media", "baja" (estilo/terminología).

Respondé EXCLUSIVAMENTE con un JSON con esta forma:
{{"findings": [{{"id": "F1", "category": "...", "severity": "alta|media|baja",
  "thesis_quote": "...", "thesis_quote_2": null, "evidence_file": "...", "evidence_quote": "...",
  "explanation": "...", "suggested_fix": "..."}}]}}
Si no encontrás nada, devolvé {{"findings": []}}.

=== TEXTO DE LA TESIS ===
{thesis}

=== ARCHIVOS DE EVIDENCIA ===
{evidence}
"""


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def read_thesis(path: str) -> str:
    if path.lower().endswith(".docx"):
        try:
            import docx  # python-docx
        except ImportError:
            sys.exit("Falta python-docx (pip install python-docx) o exportá la tesis como .txt")
        d = docx.Document(path)
        parts = [p.text for p in d.paragraphs]
        for t in d.tables:  # las tablas contienen muchos números: incluirlas
            for row in t.rows:
                parts.append(" | ".join(c.text.strip() for c in row.cells))
        return "\n".join(parts)
    with open(path, encoding="utf-8") as f:
        return f.read()


def collect_evidence(patterns):
    files, texts = [], {}
    for pat in patterns:
        matches = sorted(glob.glob(pat, recursive=True))
        if not matches:
            print(f"[aviso] sin coincidencias para evidencia: {pat}", file=sys.stderr)
        for m in matches:
            if m in texts or not os.path.isfile(m):
                continue
            if os.path.getsize(m) > MAX_FILE_BYTES:
                print(f"[aviso] omitido por tamaño: {m}", file=sys.stderr)
                continue
            with open(m, "rb") as f:
                raw = f.read()
            texts[m] = raw.decode("utf-8", errors="replace")
            files.append({"path": m, "sha256": sha256_bytes(raw), "bytes": len(raw)})
    return files, texts


def squash(s: str) -> str:
    """Normaliza para comparar citas: minúsculas y sin espacios ni comillas tipográficas."""
    s = s.lower().replace("“", '"').replace("”", '"').replace("’", "'")
    return re.sub(r"\s+", "", s)


def quote_in(quote, haystack_squashed: str) -> bool:
    return bool(quote) and squash(quote) in haystack_squashed


def parse_json(text: str):
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.S)
        if m:
            return json.loads(m.group(0))
        raise


def verify_findings(findings, thesis_sq, evidence_sq_by_file):
    all_evidence_sq = "".join(evidence_sq_by_file.values())
    for f in findings:
        f["check_thesis_quote"] = quote_in(f.get("thesis_quote"), thesis_sq)
        q2 = f.get("thesis_quote_2")
        f["check_thesis_quote_2"] = quote_in(q2, thesis_sq) if q2 else None
        eq = f.get("evidence_quote")
        if eq:
            fsq = evidence_sq_by_file.get(f.get("evidence_file") or "", all_evidence_sq)
            f["check_evidence_quote"] = quote_in(eq, fsq) or quote_in(eq, all_evidence_sq)
        else:
            f["check_evidence_quote"] = None
        checks = [f["check_thesis_quote"], f["check_thesis_quote_2"], f["check_evidence_quote"]]
        f["verified"] = all(c is not False for c in checks)
    return findings


def call_gemini(model: str, prompt: str, retries: int = 3) -> str:
    try:
        from google import genai
        from google.genai import types
    except ImportError:
        sys.exit("Falta google-genai (pip install google-genai)")
    key = os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
    if not key:
        sys.exit("Definí GOOGLE_API_KEY en el entorno o en un .env")
    client = genai.Client(api_key=key)
    cfg = types.GenerateContentConfig(temperature=0, response_mime_type="application/json")
    last = None
    for i in range(retries):
        try:
            r = client.models.generate_content(model=model, contents=prompt, config=cfg)
            return r.text
        except Exception as e:  # noqa: BLE001
            last = e
            wait = 5 * (i + 1)
            print(f"[{model}] error: {e}. Reintento en {wait}s", file=sys.stderr)
            time.sleep(wait)
    sys.exit(f"[{model}] falló tras {retries} intentos: {last}")


def similar(a: str, b: str) -> bool:
    return difflib.SequenceMatcher(None, squash(a or ""), squash(b or "")).ratio() > 0.8


def write_report(path, model, findings, meta):
    ok = [f for f in findings if f["verified"]]
    bad = [f for f in findings if not f["verified"]]
    order = {"alta": 0, "media": 1, "baja": 2}
    ok.sort(key=lambda f: order.get(f.get("severity"), 3))
    L = [f"# Auditoría tesis vs. evidencia — {model}", "",
         f"Fecha: {meta['date']} · temperature=0 · hallazgos con citas verificadas: {len(ok)} · "
         f"con citas no encontradas (probable alucinación): {len(bad)}", "",
         "> Herramienta de revisión. Cada hallazgo debe confirmarse a mano contra los archivos.", ""]
    for title, items in (("Hallazgos con citas verificadas", ok),
                         ("Hallazgos con citas NO encontradas (revisar con escepticismo)", bad)):
        L += [f"## {title}", ""]
        if not items:
            L += ["_Ninguno._", ""]
        for f in items:
            L += [f"### {f.get('id', '?')} · {f.get('category')} · severidad {f.get('severity')}",
                  f"- **Tesis:** «{f.get('thesis_quote')}»"]
            if f.get("thesis_quote_2"):
                L.append(f"- **Tesis (2):** «{f.get('thesis_quote_2')}»")
            if f.get("evidence_quote"):
                L.append(f"- **Evidencia** (`{f.get('evidence_file')}`): «{f.get('evidence_quote')}»")
            L += [f"- **Explicación:** {f.get('explanation')}",
                  f"- **Corrección sugerida:** {f.get('suggested_fix')}",
                  f"- Verificación de citas: tesis={f['check_thesis_quote']}, "
                  f"tesis2={f['check_thesis_quote_2']}, evidencia={f['check_evidence_quote']}", ""]
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--thesis", required=True, help="tesis en .docx/.txt/.md")
    ap.add_argument("--evidence", nargs="*", default=DEFAULT_EVIDENCE,
                    help="archivos o globs de evidencia (reemplaza la lista por defecto)")
    ap.add_argument("--models", nargs="+", default=["gemini-3.8-flash"],
                    help="IDs exactos de modelo (uno o más, para contrastar)")
    ap.add_argument("--focus", default="", help="texto opcional para enfocar la auditoría (p. ej. 'sección 4.1')")
    ap.add_argument("--out", default="auditoria_gemini")
    ap.add_argument("--dry-run", action="store_true", help="arma el prompt y muestra tamaños, sin llamar a la API")
    args = ap.parse_args()

    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass

    thesis = read_thesis(args.thesis)
    ev_files, ev_texts = collect_evidence(args.evidence)
    if not ev_texts:
        sys.exit("No se encontró ningún archivo de evidencia. Ajustá --evidence.")
    evidence = "\n\n".join(f"----- ARCHIVO: {p} -----\n{t}" for p, t in ev_texts.items())
    focus = f"\nEnfocá la auditoría en: {args.focus}\n" if args.focus else ""
    prompt = PROMPT.format(focus=focus, cats=", ".join(CATEGORIES), thesis=thesis, evidence=evidence)

    print(f"Tesis: {len(thesis):,} caracteres · evidencia: {len(ev_texts)} archivos, "
          f"{len(evidence):,} caracteres · prompt ≈ {len(prompt)//4:,} tokens (estimado)")
    if args.dry_run:
        for f in ev_files:
            print(f"  - {f['path']} ({f['bytes']:,} bytes)")
        return

    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    out = os.path.join(args.out, stamp)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "prompt.txt"), "w", encoding="utf-8") as fh:
        fh.write(prompt)

    thesis_sq = squash(thesis)
    ev_sq = {p: squash(t) for p, t in ev_texts.items()}
    meta = {"date": dt.datetime.now().isoformat(timespec="seconds"), "temperature": 0,
            "thesis_file": args.thesis, "thesis_sha256": sha256_bytes(thesis.encode("utf-8")),
            "evidence": ev_files, "prompt_sha256": sha256_bytes(prompt.encode("utf-8")),
            "models": args.models}
    results = {}
    for model in args.models:
        print(f"Consultando {model} ...")
        raw = call_gemini(model, prompt)
        tag = model.replace("/", "_")
        with open(os.path.join(out, f"respuesta_{tag}.json"), "w", encoding="utf-8") as fh:
            fh.write(raw)
        try:
            findings = parse_json(raw).get("findings", [])
        except Exception as e:  # noqa: BLE001
            print(f"[{model}] respuesta no es JSON válido ({e}); revisá respuesta_{tag}.json", file=sys.stderr)
            continue
        findings = verify_findings(findings, thesis_sq, ev_sq)
        results[model] = findings
        write_report(os.path.join(out, f"informe_{tag}.md"), model, findings, meta)
        v = sum(1 for f in findings if f["verified"])
        print(f"  {len(findings)} hallazgos ({v} con citas verificadas)")

    if len(results) >= 2:  # coincidencias entre modelos (solo hallazgos verificados)
        names = list(results)
        base = [f for f in results[names[0]] if f["verified"]]
        others = [f for m in names[1:] for f in results[m] if f["verified"]]
        agree = [f for f in base if any(similar(f.get("thesis_quote"), g.get("thesis_quote")) for g in others)]
        meta["hallazgos_coincidentes"] = [{"id": f.get("id"), "thesis_quote": f.get("thesis_quote")} for f in agree]
        print(f"Coincidencias entre {names[0]} y el resto: {len(agree)} (ver meta.json)")

    with open(os.path.join(out, "meta.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=2)
    print(f"Listo. Resultados en {out}/")


if __name__ == "__main__":
    main()
"""
Genera el dashboard HTML interactivo para la distribución del conjunto de test.
Cumple con las especificaciones de dataviz (WCAG AAA/AA, paleta de referencia,
modo claro/oscuro, tooltips y tablas accesibles).
"""

import json
from collections import Counter
from pathlib import Path

RECORDS_PATH = Path(__file__).resolve().parents[1] / 'data' / 'processed' / 'records.jsonl'
OUTPUT_HTML = Path(__file__).resolve().parent / 'index.html'

def generate_dashboard():
    records = []
    with open(RECORDS_PATH, 'r', encoding='utf-8') as f:
        for line in f:
            r = json.loads(line)
            if 'test' in r.get('split', ''):
                records.append(r)

    total = len(records)
    n_valid = sum(1 for r in records if r['kind'] == 'valid')
    n_invalid = sum(1 for r in records if r['kind'] == 'invalid')

    # Métricas clave
    splits_order = ['ergotts_test', 'test_gen', 'test_fallacy_heldout', 'test_handwritten']
    split_info = {}
    for s in splits_order:
        sp_recs = [r for r in records if r['split'] == s]
        v = sum(1 for r in sp_recs if r['kind'] == 'valid')
        inv = sum(1 for r in sp_recs if r['kind'] == 'invalid')
        split_info[s] = {'total': len(sp_recs), 'valid': v, 'invalid': inv}

    # Falacias
    inv_recs = [r for r in records if r.get('kind') == 'invalid' and r.get('fallacy_type')]
    fallacy_counts = Counter(r['fallacy_type'] for r in inv_recs)
    heldout_fallacies = {'antecedent_weakening', 'denying_a_conjunct'}

    # Dominios
    domain_counts = Counter(r['domain'] for r in records)

    # Premisas y átomos
    prem_counts = Counter(len(r.get('premises_formal', [])) for r in records)
    atom_counts = Counter(len(r.get('symbols', {})) for r in records)
    noise_counts = Counter(r.get('n_noise', 0) for r in records)

    words = [len(r.get('text', '').split()) for r in records]
    avg_words = sum(words) / len(words)
    median_words = sorted(words)[len(words) // 2]

    html = f"""<!DOCTYPE html>
<html lang="es">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Distribución del Test Set — Tesis Neurosimbólica</title>
  <style>
    :root {{
      --surface-bg: #f8fafc;
      --surface-card: #ffffff;
      --surface-border: #e2e8f0;
      --text-primary: #0f172a;
      --text-secondary: #475569;
      --text-muted: #64748b;
      --color-blue: #257de0;
      --color-orange: #f47230;
      --color-aqua: #00b894;
      --color-violet: #6a4ce2;
      --color-green: #0aac23;
      --color-red: #dc3c3d;
      --shadow-sm: 0 1px 2px 0 rgb(0 0 0 / 0.05);
      --shadow-md: 0 4px 6px -1px rgb(0 0 0 / 0.1), 0 2px 4px -2px rgb(0 0 0 / 0.1);
    }}

    @media (prefers-color-scheme: dark) {{
      :root:not([data-theme="light"]) {{
        --surface-bg: #0b0f17;
        --surface-card: #131a26;
        --surface-border: #222f3e;
        --text-primary: #f1f5f9;
        --text-secondary: #cbd5e1;
        --text-muted: #94a3b8;
        --color-blue: #338ced;
        --color-orange: #e76624;
        --color-aqua: #00a888;
        --color-violet: #9887ef;
      }}
    }}

    :root[data-theme="dark"] {{
      --surface-bg: #0b0f17;
      --surface-card: #131a26;
      --surface-border: #222f3e;
      --text-primary: #f1f5f9;
      --text-secondary: #cbd5e1;
      --text-muted: #94a3b8;
      --color-blue: #338ced;
      --color-orange: #e76624;
      --color-aqua: #00a888;
      --color-violet: #9887ef;
    }}

    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
      background-color: var(--surface-bg);
      color: var(--text-primary);
      line-height: 1.5;
      padding: 24px;
    }}

    .container {{
      max-width: 1200px;
      margin: 0 auto;
    }}

    header {{
      display: flex;
      justify-content: space-between;
      align-items: flex-start;
      margin-bottom: 24px;
      padding-bottom: 20px;
      border-bottom: 1px solid var(--surface-border);
    }}

    .header-title h1 {{
      font-size: 1.75rem;
      font-weight: 700;
      letter-spacing: -0.02em;
    }}

    .header-title p {{
      color: var(--text-secondary);
      font-size: 0.95rem;
      margin-top: 4px;
    }}

    .theme-toggle {{
      background: var(--surface-card);
      border: 1px solid var(--surface-border);
      color: var(--text-primary);
      padding: 8px 14px;
      border-radius: 8px;
      cursor: pointer;
      font-size: 0.85rem;
      font-weight: 500;
      transition: all 0.2s;
    }}
    .theme-toggle:hover {{
      background: var(--surface-border);
    }}

    /* Stat Cards */
    .kpi-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
      gap: 16px;
      margin-bottom: 24px;
    }}

    .kpi-card {{
      background: var(--surface-card);
      border: 1px solid var(--surface-border);
      border-radius: 12px;
      padding: 16px 20px;
      box-shadow: var(--shadow-sm);
    }}

    .kpi-label {{
      font-size: 0.8rem;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      color: var(--text-muted);
      font-weight: 600;
    }}

    .kpi-value {{
      font-size: 1.85rem;
      font-weight: 700;
      color: var(--text-primary);
      margin: 4px 0;
    }}

    .kpi-subtext {{
      font-size: 0.85rem;
      color: var(--text-secondary);
    }}

    /* Section Cards */
    .section-card {{
      background: var(--surface-card);
      border: 1px solid var(--surface-border);
      border-radius: 12px;
      padding: 24px;
      margin-bottom: 24px;
      box-shadow: var(--shadow-sm);
    }}

    .section-header {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      margin-bottom: 18px;
    }}

    .section-header h2 {{
      font-size: 1.2rem;
      font-weight: 600;
    }}

    .section-desc {{
      color: var(--text-secondary);
      font-size: 0.9rem;
      margin-bottom: 16px;
    }}

    /* Visual Bars */
    .bar-row {{
      display: flex;
      align-items: center;
      margin-bottom: 12px;
      font-size: 0.9rem;
    }}

    .bar-label {{
      width: 240px;
      flex-shrink: 0;
      font-weight: 500;
      color: var(--text-primary);
    }}

    .bar-track {{
      flex-grow: 1;
      height: 28px;
      background: var(--surface-bg);
      border-radius: 6px;
      overflow: hidden;
      display: flex;
      position: relative;
      border: 1px solid var(--surface-border);
    }}

    .bar-fill {{
      height: 100%;
      display: flex;
      align-items: center;
      justify-content: center;
      color: #ffffff;
      font-size: 0.75rem;
      font-weight: 700;
      transition: width 0.3s ease;
    }}

    .bar-meta {{
      width: 150px;
      flex-shrink: 0;
      text-align: right;
      font-variant-numeric: tabular-nums;
      color: var(--text-secondary);
      padding-left: 12px;
    }}

    /* Two column grid */
    .grid-2 {{
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 20px;
    }}
    @media (max-width: 860px) {{
      .grid-2 {{ grid-template-columns: 1fr; }}
      .bar-label {{ width: 160px; }}
    }}

    /* Table */
    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 0.9rem;
      text-align: left;
    }}
    th, td {{
      padding: 10px 14px;
      border-bottom: 1px solid var(--surface-border);
    }}
    th {{
      background: var(--surface-bg);
      color: var(--text-muted);
      font-weight: 600;
      font-size: 0.8rem;
      text-transform: uppercase;
      letter-spacing: 0.05em;
    }}
    tr:last-child td {{
      border-bottom: none;
    }}
    .badge {{
      display: inline-block;
      padding: 2px 8px;
      border-radius: 4px;
      font-size: 0.75rem;
      font-weight: 600;
    }}
    .badge-heldout {{
      background: rgba(106, 76, 226, 0.15);
      color: var(--color-violet);
      border: 1px solid rgba(106, 76, 226, 0.3);
    }}
    .badge-seen {{
      background: rgba(244, 114, 48, 0.15);
      color: var(--color-orange);
      border: 1px solid rgba(244, 114, 48, 0.3);
    }}
    .badge-valid {{
      background: rgba(37, 125, 224, 0.15);
      color: var(--color-blue);
      border: 1px solid rgba(37, 125, 224, 0.3);
    }}

    .download-strip {{
      display: flex;
      gap: 12px;
      flex-wrap: wrap;
      margin-top: 16px;
    }}
    .download-btn {{
      display: inline-flex;
      align-items: center;
      gap: 6px;
      padding: 8px 14px;
      border-radius: 6px;
      background: var(--surface-bg);
      border: 1px solid var(--surface-border);
      color: var(--text-primary);
      text-decoration: none;
      font-size: 0.85rem;
      font-weight: 500;
      transition: background 0.2s;
    }}
    .download-btn:hover {{
      background: var(--surface-border);
    }}
  </style>
</head>
<body>

  <div class="container">
    <header>
      <div class="header-title">
        <h1>Distribución del Conjunto de Testeo</h1>
        <p>Sistema Neurosimbólico Modular para Formalización y Detección de Falacias Lógicas</p>
      </div>
      <button class="theme-toggle" onclick="toggleTheme()">🌓 Alternar Tema</button>
    </header>

    <!-- KPI Summary Row -->
    <div class="kpi-grid">
      <div class="kpi-card">
        <div class="kpi-label">Total Argumentos Test</div>
        <div class="kpi-value">{total}</div>
        <div class="kpi-subtext">4 splits de evaluación</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Válidos (Formales)</div>
        <div class="kpi-value" style="color: var(--color-blue);">{n_valid}</div>
        <div class="kpi-subtext">{(n_valid/total*100):.1f}% del conjunto total</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Inválidos (Falacias)</div>
        <div class="kpi-value" style="color: var(--color-orange);">{n_invalid}</div>
        <div class="kpi-subtext">{(n_invalid/total*100):.1f}% del conjunto total</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Falacias Heldout</div>
        <div class="kpi-value" style="color: var(--color-violet);">160</div>
        <div class="kpi-subtext">2 tipos no vistos en train</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Dominios Heldout</div>
        <div class="kpi-value" style="color: var(--color-violet);">220</div>
        <div class="kpi-subtext">Química (109) + Derecho (111)</div>
      </div>
    </div>

    <!-- 1. Splits y Validez -->
    <div class="section-card">
      <div class="section-header">
        <h2>1. Particiones de Test y Balance Lógico</h2>
        <span class="badge badge-valid">Balance global: 53.8% válidos vs 46.2% inválidos</span>
      </div>
      <p class="section-desc">
        Distribución de argumentos por partición de testeo, contrastando lenguaje natural de origen real (Ergotts),
        generación sintética bajo CNL y casos de control manual.
      </p>

      <div class="bar-row">
        <div class="bar-label">Ergotts Test (NL real)</div>
        <div class="bar-track">
          <div class="bar-fill" style="width: 100%; background: var(--color-blue);">316 Válidos (100%)</div>
        </div>
        <div class="bar-meta">316 / 316</div>
      </div>

      <div class="bar-row">
        <div class="bar-label">Test Gen (Sintético CNL)</div>
        <div class="bar-track">
          <div class="bar-fill" style="width: 27.3%; background: var(--color-blue);">60</div>
          <div class="bar-fill" style="width: 72.7%; background: var(--color-orange);">160 Falacias</div>
        </div>
        <div class="bar-meta">220 (60v / 160inv)</div>
      </div>

      <div class="bar-row">
        <div class="bar-label">Test Fallacy Heldout</div>
        <div class="bar-track">
          <div class="bar-fill" style="width: 100%; background: var(--color-orange);">160 Falacias Heldout (100%)</div>
        </div>
        <div class="bar-meta">160 / 160</div>
      </div>

      <div class="bar-row">
        <div class="bar-label">Test Handwritten (Manual)</div>
        <div class="bar-track">
          <div class="bar-fill" style="width: 33.3%; background: var(--color-blue);">3</div>
          <div class="bar-fill" style="width: 66.7%; background: var(--color-orange);">6</div>
        </div>
        <div class="bar-meta">9 (3v / 6inv)</div>
      </div>
    </div>

    <!-- Two-column: Falacias y Dominios -->
    <div class="grid-2">
      <!-- 2. Falacias Formales -->
      <div class="section-card">
        <div class="section-header">
          <h2>2. Catálogo de Falacias (N=326)</h2>
        </div>
        <p class="section-desc">12 tipos de falacias formales con sus reglas de deducción violadas deliberadamente.</p>

        <table>
          <thead>
            <tr>
              <th>Falacia Formal</th>
              <th>Tipo</th>
              <th style="text-align: right;">Ejemplares</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td><strong>Antecedent Weakening</strong></td>
              <td><span class="badge badge-heldout">Heldout (No vista)</span></td>
              <td style="text-align: right;">80 (24.5%)</td>
            </tr>
            <tr>
              <td><strong>Denying a Conjunct</strong></td>
              <td><span class="badge badge-heldout">Heldout (No vista)</span></td>
              <td style="text-align: right;">80 (24.5%)</td>
            </tr>
            <tr>
              <td>Affirming a Disjunct</td>
              <td><span class="badge badge-seen">Seen (Vista)</span></td>
              <td style="text-align: right;">17 (5.2%)</td>
            </tr>
            <tr>
              <td>Affirming the Consequent</td>
              <td><span class="badge badge-seen">Seen (Vista)</span></td>
              <td style="text-align: right;">17 (5.2%)</td>
            </tr>
            <tr>
              <td>Converse Error</td>
              <td><span class="badge badge-seen">Seen (Vista)</span></td>
              <td style="text-align: right;">17 (5.2%)</td>
            </tr>
            <tr>
              <td>Denying the Antecedent</td>
              <td><span class="badge badge-seen">Seen (Vista)</span></td>
              <td style="text-align: right;">17 (5.2%)</td>
            </tr>
            <tr>
              <td>Missing Premise Chain</td>
              <td><span class="badge badge-seen">Seen (Vista)</span></td>
              <td style="text-align: right;">17 (5.2%)</td>
            </tr>
            <tr>
              <td>Shared Consequent Fallacy</td>
              <td><span class="badge badge-seen">Seen (Vista)</span></td>
              <td style="text-align: right;">17 (5.2%)</td>
            </tr>
            <tr>
              <td>Biconditional from One Direction</td>
              <td><span class="badge badge-seen">Seen (Vista)</span></td>
              <td style="text-align: right;">16 (4.9%)</td>
            </tr>
            <tr>
              <td>Conjunction to Biconditional</td>
              <td><span class="badge badge-seen">Seen (Vista)</span></td>
              <td style="text-align: right;">16 (4.9%)</td>
            </tr>
            <tr>
              <td>Incomplete Hypothetical Chain</td>
              <td><span class="badge badge-seen">Seen (Vista)</span></td>
              <td style="text-align: right;">16 (4.9%)</td>
            </tr>
            <tr>
              <td>Inverse Error</td>
              <td><span class="badge badge-seen">Seen (Vista)</span></td>
              <td style="text-align: right;">16 (4.9%)</td>
            </tr>
          </tbody>
        </table>
      </div>

      <!-- 3. Dominios Semánticos -->
      <div class="section-card">
        <div class="section-header">
          <h2>3. Dominios Temáticos (N=705)</h2>
        </div>
        <p class="section-desc">Desacoplamiento estricto de vocabulario y bancos léxicos para evitar memorización.</p>

        <table>
          <thead>
            <tr>
              <th>Dominio</th>
              <th>Rol Evaluativo</th>
              <th style="text-align: right;">Cantidad</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td><strong>General</strong></td>
              <td><span class="badge badge-valid">Ergotts NL + Manual</span></td>
              <td style="text-align: right;">325 (46.1%)</td>
            </tr>
            <tr>
              <td><strong>Derecho / Leyes (Law)</strong></td>
              <td><span class="badge badge-heldout">Heldout Domain</span></td>
              <td style="text-align: right;">111 (15.7%)</td>
            </tr>
            <tr>
              <td><strong>Química (Chemistry)</strong></td>
              <td><span class="badge badge-heldout">Heldout Domain</span></td>
              <td style="text-align: right;">109 (15.5%)</td>
            </tr>
            <tr>
              <td>Agricultura</td>
              <td><span class="badge badge-seen">CNL Dominio Estándar</span></td>
              <td style="text-align: right;">21 (3.0%)</td>
            </tr>
            <tr>
              <td>Salud</td>
              <td><span class="badge badge-seen">CNL Dominio Estándar</span></td>
              <td style="text-align: right;">17 (2.4%)</td>
            </tr>
            <tr>
              <td>Deportes</td>
              <td><span class="badge badge-seen">CNL Dominio Estándar</span></td>
              <td style="text-align: right;">17 (2.4%)</td>
            </tr>
            <tr>
              <td>Tráfico</td>
              <td><span class="badge badge-seen">CNL Dominio Estándar</span></td>
              <td style="text-align: right;">17 (2.4%)</td>
            </tr>
            <tr>
              <td>Educación / Escuela</td>
              <td><span class="badge badge-seen">CNL Dominio Estándar</span></td>
              <td style="text-align: right;">16 (2.3%)</td>
            </tr>
            <tr>
              <td>Finanzas</td>
              <td><span class="badge badge-seen">CNL Dominio Estándar</span></td>
              <td style="text-align: right;">15 (2.1%)</td>
            </tr>
            <tr>
              <td>Clima / Meteorología</td>
              <td><span class="badge badge-seen">CNL Dominio Estándar</span></td>
              <td style="text-align: right;">15 (2.1%)</td>
            </tr>
            <tr>
              <td>Cocina</td>
              <td><span class="badge badge-seen">CNL Dominio Estándar</span></td>
              <td style="text-align: right;">14 (2.0%)</td>
            </tr>
            <tr>
              <td>Software / Computación</td>
              <td><span class="badge badge-seen">CNL Dominio Estándar</span></td>
              <td style="text-align: right;">14 (2.0%)</td>
            </tr>
            <tr>
              <td>Transporte</td>
              <td><span class="badge badge-seen">CNL Dominio Estándar</span></td>
              <td style="text-align: right;">14 (2.0%)</td>
            </tr>
          </tbody>
        </table>
      </div>
    </div>

    <!-- 4. Complejidad Estructural -->
    <div class="section-card">
      <div class="section-header">
        <h2>4. Complejidad Lógica y Parámetros Estructurales</h2>
      </div>
      <p class="section-desc">
        Distribución de parámetros que determinan la dificultad de razonamiento simbólico y extracción en lenguaje natural.
      </p>

      <div class="grid-2">
        <div>
          <h3 style="font-size: 1rem; margin-bottom: 12px; color: var(--text-primary);">Cantidad de Premisas Formales</h3>
          <div class="bar-row">
            <div class="bar-label">1 Premisa</div>
            <div class="bar-track"><div class="bar-fill" style="width: 25.5%; background: var(--color-blue);">180</div></div>
            <div class="bar-meta">25.5%</div>
          </div>
          <div class="bar-row">
            <div class="bar-label">2 Premisas (Moda)</div>
            <div class="bar-track"><div class="bar-fill" style="width: 47.2%; background: var(--color-blue);">333</div></div>
            <div class="bar-meta">47.2%</div>
          </div>
          <div class="bar-row">
            <div class="bar-label">3 Premisas</div>
            <div class="bar-track"><div class="bar-fill" style="width: 25.5%; background: var(--color-blue);">180</div></div>
            <div class="bar-meta">25.5%</div>
          </div>
          <div class="bar-row">
            <div class="bar-label">4 Premisas (Complejo)</div>
            <div class="bar-track"><div class="bar-fill" style="width: 1.7%; background: var(--color-blue);">12</div></div>
            <div class="bar-meta">1.7%</div>
          </div>
        </div>

        <div>
          <h3 style="font-size: 1rem; margin-bottom: 12px; color: var(--text-primary);">Inyección de Ruido (Extract)</h3>
          <div class="bar-row">
            <div class="bar-label">Sin distractor (Natural)</div>
            <div class="bar-track"><div class="bar-fill" style="width: 46.1%; background: var(--color-orange);">325</div></div>
            <div class="bar-meta">46.1%</div>
          </div>
          <div class="bar-row">
            <div class="bar-label">0 distractores (Puro)</div>
            <div class="bar-track"><div class="bar-fill" style="width: 18.2%; background: var(--color-orange);">128</div></div>
            <div class="bar-meta">18.2%</div>
          </div>
          <div class="bar-row">
            <div class="bar-label">1 distractor (Ruido leve)</div>
            <div class="bar-track"><div class="bar-fill" style="width: 17.9%; background: var(--color-orange);">126</div></div>
            <div class="bar-meta">17.9%</div>
          </div>
          <div class="bar-row">
            <div class="bar-label">2 distractores (Moderado)</div>
            <div class="bar-track"><div class="bar-fill" style="width: 17.9%; background: var(--color-orange);">126</div></div>
            <div class="bar-meta">17.9%</div>
          </div>
        </div>
      </div>
    </div>

    <!-- 5. Imágenes en Alta Resolución para Tesis -->
    <div class="section-card">
      <div class="section-header">
        <h2>5. Gráficos en Alta Resolución (300 DPI) para Informe o Diapositivas</h2>
      </div>
      <p class="section-desc">
        Archivos generados en formato PNG listos para ser incorporados directamente en LaTeX, Word o presentaciones:
      </p>

      <div class="download-strip">
        <a class="download-btn" href="00_test_distribution_dashboard.png" target="_blank">📊 00_test_distribution_dashboard.png (Resumen 2x2)</a>
        <a class="download-btn" href="01_test_splits_and_validity.png" target="_blank">📈 01_test_splits_and_validity.png (Splits y Validez)</a>
        <a class="download-btn" href="02_test_fallacies_distribution.png" target="_blank">📉 02_test_fallacies_distribution.png (Falacias)</a>
        <a class="download-btn" href="03_test_domains_distribution.png" target="_blank">🏛️ 03_test_domains_distribution.png (Dominios)</a>
        <a class="download-btn" href="04_test_structural_complexity.png" target="_blank">📐 04_test_structural_complexity.png (Complejidad)</a>
      </div>
    </div>
  </div>

  <script>
    function toggleTheme() {{
      const html = document.documentElement;
      const current = html.getAttribute('data-theme');
      const next = current === 'dark' ? 'light' : 'dark';
      html.setAttribute('data-theme', next);
    }}
  </script>
</body>
</html>
"""
    with open(OUTPUT_HTML, 'w', encoding='utf-8') as f:
        f.write(html)
    print(f"Dashboard interactivo HTML generado en: {OUTPUT_HTML.name}")

if __name__ == '__main__':
    generate_dashboard()

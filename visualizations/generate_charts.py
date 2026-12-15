"""
Generador de visualizaciones de la distribución de datos de testeo.
Diseñado bajo las directrices de dataviz (accesibilidad CVD, contraste WCAG,
labels directos, sin redundancia visual ni gráficos de doble eje).
"""

import json
from collections import Counter
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

# Configurar estilo global de matplotlib
plt.rcParams['font.sans-serif'] = ['Segoe UI', 'DejaVu Sans', 'Arial', 'Helvetica']
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['figure.dpi'] = 300
plt.rcParams['axes.edgecolor'] = '#d1d5db'
plt.rcParams['axes.linewidth'] = 0.8

# Colores de la paleta de referencia (dataviz/palette.md)
COLOR_BLUE = '#257de0'       # Slot 1
COLOR_ORANGE = '#f47230'     # Slot 2
COLOR_AQUA = '#00b894'       # Slot 3
COLOR_VIOLET = '#6a4ce2'     # Slot 7
COLOR_RED = '#ec4647'        # Slot 8
COLOR_GREEN = '#0aac23'      # Status good / valid
COLOR_CRITICAL = '#dc3c3d'   # Status critical / invalid
COLOR_GRAY_LIGHT = '#f3f4f6'
COLOR_GRAY_BORDER = '#e5e7eb'
COLOR_TEXT_PRIMARY = '#191919'
COLOR_TEXT_MUTED = '#595959'

OUTPUT_DIR = Path(__file__).resolve().parent

def load_test_records():
    records_path = Path(__file__).resolve().parents[1] / 'data' / 'processed' / 'records.jsonl'
    test_records = []
    with open(records_path, 'r', encoding='utf-8') as f:
        for line in f:
            r = json.loads(line)
            if 'test' in r.get('split', ''):
                test_records.append(r)
    return test_records

records = load_test_records()
print(f"Total registros de test cargados: {len(records)}")

# ==============================================================================
# 1. SPLITS Y VALIDEZ LÓGICA (Valid vs Invalid)
# ==============================================================================
def plot_splits_and_validity(records):
    splits_order = ['ergotts_test', 'test_gen', 'test_fallacy_heldout', 'test_handwritten']
    split_labels = {
        'ergotts_test': 'Ergotts Test\n(Lenguaje natural real)',
        'test_gen': 'Test Gen\n(Sintético CNL)',
        'test_fallacy_heldout': 'Test Fallacy Heldout\n(Falacias no vistas)',
        'test_handwritten': 'Test Handwritten\n(Control manual)'
    }

    counts_valid = []
    counts_invalid = []

    for sp in splits_order:
        sp_records = [r for r in records if r['split'] == sp]
        n_valid = sum(1 for r in sp_records if r['kind'] == 'valid')
        n_invalid = sum(1 for r in sp_records if r['kind'] == 'invalid')
        counts_valid.append(n_valid)
        counts_invalid.append(n_invalid)

    y = np.arange(len(splits_order))
    height = 0.55

    fig, ax = plt.subplots(figsize=(10, 5))
    fig.patch.set_facecolor('#ffffff')
    ax.set_facecolor('#ffffff')

    # Barras apiladas horizontales
    b_valid = ax.barh(y, counts_valid, height, label='Válido (Argumento formalmente válido)', color=COLOR_BLUE, edgecolor='none')
    b_invalid = ax.barh(y, counts_invalid, height, left=counts_valid, label='Inválido (Falacia formal)', color=COLOR_ORANGE, edgecolor='none')

    # Etiquetas en las barras
    for i, (v, inv) in enumerate(zip(counts_valid, counts_invalid)):
        total = v + inv
        pct_v = (v / total * 100) if total > 0 else 0
        pct_inv = (inv / total * 100) if total > 0 else 0

        if total > 20:
            if v > 20:
                ax.text(v / 2, i, f"{v}\n({pct_v:.0f}%)", ha='center', va='center', color='#ffffff', fontweight='bold', fontsize=9)
            if inv > 20:
                ax.text(v + inv / 2, i, f"{inv}\n({pct_inv:.0f}%)", ha='center', va='center', color='#ffffff', fontweight='bold', fontsize=9)
            ax.text(total + 8, i, f"Total: {total}", ha='left', va='center', color=COLOR_TEXT_PRIMARY, fontweight='bold', fontsize=9)
        else:
            ax.text(total + 8, i, f"Total: {total} ({v} vál. / {inv} inv.)", ha='left', va='center', color=COLOR_TEXT_PRIMARY, fontweight='bold', fontsize=9)

    ax.set_yticks(y)
    ax.set_yticklabels([split_labels[s] for s in splits_order], fontsize=10, color=COLOR_TEXT_PRIMARY)
    ax.invert_yaxis()
    ax.set_xlabel('Número de Ejemplares en Test', fontsize=10, color=COLOR_TEXT_PRIMARY, labelpad=8)
    ax.set_xlim(0, 370)

    # Cuadrícula horizontal sutil
    ax.grid(axis='x', linestyle='--', alpha=0.5, color=COLOR_GRAY_BORDER)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # Leyenda limpia
    ax.legend(loc='lower right', frameon=True, facecolor='#ffffff', edgecolor=COLOR_GRAY_BORDER, fontsize=9)

    plt.title('Distribución del Test Set por Partición y Validez Lógica (N=705)\nBalance Global: 379 Válidos (53.8%) vs 326 Inválidos (46.2%)',
              fontsize=12, fontweight='bold', color=COLOR_TEXT_PRIMARY, pad=15, loc='left')

    plt.tight_layout()
    output_file = OUTPUT_DIR / '01_test_splits_and_validity.png'
    plt.savefig(output_file, dpi=300)
    plt.close()
    print(f"Guardado: {output_file.name}")

# ==============================================================================
# 2. DISTRIBUCIÓN DE FALACIAS FORMALES (Heldout vs Seen)
# ==============================================================================
def plot_fallacies_distribution(records):
    invalid_records = [r for r in records if r.get('kind') == 'invalid' and r.get('fallacy_type')]
    fallacy_counts = Counter(r['fallacy_type'] for r in invalid_records)

    # Separar heldout de vistas
    heldout_fallacies = {'antecedent_weakening', 'denying_a_conjunct'}

    # Traducción o nombres amigables
    fallacy_names = {
        'antecedent_weakening': 'Antecedent Weakening [Heldout]',
        'denying_a_conjunct': 'Denying a Conjunct [Heldout]',
        'affirming_a_disjunct': 'Affirming a Disjunct',
        'affirming_the_consequent': 'Affirming the Consequent',
        'biconditional_from_one_direction': 'Biconditional from One Direction',
        'conjunction_to_biconditional': 'Conjunction to Biconditional',
        'converse': 'Converse Error',
        'denying_the_antecedent': 'Denying the Antecedent',
        'incomplete_hypothetical_chain': 'Incomplete Hypothetical Chain',
        'inverse': 'Inverse Error',
        'missing_premise_chain': 'Missing Premise Chain',
        'shared_consequent': 'Shared Consequent Fallacy'
    }

    sorted_items = sorted(fallacy_counts.items(), key=lambda x: (x[0] in heldout_fallacies, x[1]), reverse=True)
    names = [fallacy_names.get(k, k) for k, _ in sorted_items]
    counts = [v for _, v in sorted_items]
    is_heldout = [k in heldout_fallacies for k, _ in sorted_items]

    fig, ax = plt.subplots(figsize=(11, 6))
    fig.patch.set_facecolor('#ffffff')
    ax.set_facecolor('#ffffff')

    y = np.arange(len(names))
    colors = [COLOR_VIOLET if h else COLOR_ORANGE for h in is_heldout]

    bars = ax.barh(y, counts, height=0.6, color=colors)

    for i, (b, cnt, h) in enumerate(zip(bars, counts, is_heldout)):
        pct = (cnt / len(invalid_records)) * 100
        tag = "[Heldout - No vista]" if h else "[Vista en train]"
        ax.text(cnt + 1.5, i, f"{cnt} ({pct:.1f}%) — {tag}", va='center', fontsize=8.5,
                color=COLOR_VIOLET if h else COLOR_TEXT_MUTED, fontweight='bold' if h else 'normal')

    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=9.5, color=COLOR_TEXT_PRIMARY)
    ax.invert_yaxis()
    ax.set_xlabel('Número de Argumentos Falaces en Test', fontsize=10, color=COLOR_TEXT_PRIMARY, labelpad=8)
    ax.set_xlim(0, 115)

    ax.grid(axis='x', linestyle='--', alpha=0.5, color=COLOR_GRAY_BORDER)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # Leyenda personalizada
    import matplotlib.patches as mpatches
    heldout_patch = mpatches.Patch(color=COLOR_VIOLET, label='Falacias Heldout (Test Fallacy Heldout, N=160)')
    seen_patch = mpatches.Patch(color=COLOR_ORANGE, label='Falacias Seen (Test Gen, N=160 + Hand=6)')
    ax.legend(handles=[heldout_patch, seen_patch], loc='lower right', frameon=True,
              facecolor='#ffffff', edgecolor=COLOR_GRAY_BORDER, fontsize=9)

    plt.title('Distribución del Catálogo de Falacias Formales en Test (N=326)\nComparativa entre Falacias Evaluadas de Forma Cero/Poco Disparo vs Vistas',
              fontsize=12, fontweight='bold', color=COLOR_TEXT_PRIMARY, pad=15, loc='left')

    plt.tight_layout()
    output_file = OUTPUT_DIR / '02_test_fallacies_distribution.png'
    plt.savefig(output_file, dpi=300)
    plt.close()
    print(f"Guardado: {output_file.name}")

# ==============================================================================
# 3. DISTRIBUCIÓN POR DOMINIO SEMÁNTICO (Heldout vs In-domain)
# ==============================================================================
def plot_domain_distribution(records):
    domain_counts = Counter(r['domain'] for r in records)

    domain_display = {
        'general': 'General (Ergotts + Manual)',
        'law': 'Derecho / Leyes [Heldout]',
        'chemistry': 'Química [Heldout]',
        'agriculture': 'Agricultura',
        'health': 'Salud',
        'sports': 'Deportes',
        'traffic': 'Tráfico',
        'school': 'Educación / Escuela',
        'finance': 'Finanzas',
        'weather': 'Clima / Meteorología',
        'cooking': 'Cocina',
        'software': 'Software / Computación',
        'transport': 'Transporte'
    }

    heldout_domains = {'law', 'chemistry'}
    general_domain = {'general'}

    sorted_domains = sorted(domain_counts.items(), key=lambda x: x[1], reverse=True)
    names = [domain_display.get(k, k) for k, _ in sorted_domains]
    counts = [v for _, v in sorted_domains]

    colors = []
    for k, _ in sorted_domains:
        if k in general_domain:
            colors.append(COLOR_BLUE)
        elif k in heldout_domains:
            colors.append(COLOR_VIOLET)
        else:
            colors.append(COLOR_AQUA)

    fig, ax = plt.subplots(figsize=(11, 6.5))
    fig.patch.set_facecolor('#ffffff')
    ax.set_facecolor('#ffffff')

    y = np.arange(len(names))
    bars = ax.barh(y, counts, height=0.6, color=colors)

    for i, (b, cnt, (k, _)) in enumerate(zip(bars, counts, sorted_domains)):
        pct = (cnt / len(records)) * 100
        extra = ""
        if k in general_domain:
            extra = " (Lenguaje natural original)"
        elif k in heldout_domains:
            extra = " [Dominio Heldout de Test]"
        else:
            extra = " (Dominio CNL test_fallacy_heldout)"

        ax.text(cnt + 3, i, f"{cnt} ({pct:.1f}%){extra}", va='center', fontsize=8.5,
                color=COLOR_TEXT_PRIMARY, fontweight='bold' if k in heldout_domains else 'normal')

    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=9.5, color=COLOR_TEXT_PRIMARY)
    ax.invert_yaxis()
    ax.set_xlabel('Número de Ejemplares en Test', fontsize=10, color=COLOR_TEXT_PRIMARY, labelpad=8)
    ax.set_xlim(0, 370)

    ax.grid(axis='x', linestyle='--', alpha=0.5, color=COLOR_GRAY_BORDER)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    import matplotlib.patches as mpatches
    p_gen = mpatches.Patch(color=COLOR_BLUE, label='General (Ergotts NL & Handwritten, N=325)')
    p_held = mpatches.Patch(color=COLOR_VIOLET, label='Dominios Heldout No Vistos en Train (Law & Chemistry, N=220)')
    p_cnl = mpatches.Patch(color=COLOR_AQUA, label='Dominios CNL Estándar (10 dominios en test_fallacy_heldout, N=160)')
    ax.legend(handles=[p_gen, p_held, p_cnl], loc='lower right', frameon=True,
              facecolor='#ffffff', edgecolor=COLOR_GRAY_BORDER, fontsize=9)

    plt.title('Distribución de Dominios Temáticos en el Conjunto de Test (N=705)\nEstrategia de Evaluación: Generalización a Dominios Completamente Desacoplados',
              fontsize=12, fontweight='bold', color=COLOR_TEXT_PRIMARY, pad=15, loc='left')

    plt.tight_layout()
    output_file = OUTPUT_DIR / '03_test_domains_distribution.png'
    plt.savefig(output_file, dpi=300)
    plt.close()
    print(f"Guardado: {output_file.name}")

# ==============================================================================
# 4. COMPLEJIDAD ESTRUCTURAL (Premisas, Átomos, Ruido y Palabras)
# ==============================================================================
def plot_structural_complexity(records):
    prem_counts = Counter(len(r.get('premises_formal', [])) for r in records)
    atom_counts = Counter(len(r.get('symbols', {})) for r in records)
    noise_counts = Counter(r.get('n_noise', 0) for r in records)
    word_counts = [len(r.get('text', '').split()) for r in records]

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.patch.set_facecolor('#ffffff')

    # Subplot (a): Número de premisas
    ax_a = axes[0, 0]
    ax_a.set_facecolor('#ffffff')
    sorted_prems = sorted(prem_counts.items())
    x_p = [str(k) for k, _ in sorted_prems]
    y_p = [v for _, v in sorted_prems]
    bars_p = ax_a.bar(x_p, y_p, width=0.5, color=COLOR_BLUE)
    for b, v in zip(bars_p, y_p):
        ax_a.text(b.get_x() + b.get_width()/2, v + 7, f"{v}\n({v/len(records)*100:.1f}%)",
                  ha='center', va='bottom', fontsize=8.5, color=COLOR_TEXT_PRIMARY, fontweight='bold')
    ax_a.set_title('(a) Premisas Formales por Argumento', fontsize=11, fontweight='bold', color=COLOR_TEXT_PRIMARY, loc='left')
    ax_a.set_xlabel('Cantidad de premisas', fontsize=9, color=COLOR_TEXT_MUTED)
    ax_a.set_ylabel('Frecuencia', fontsize=9, color=COLOR_TEXT_MUTED)
    ax_a.set_ylim(0, 390)
    ax_a.grid(axis='y', linestyle='--', alpha=0.5, color=COLOR_GRAY_BORDER)
    ax_a.spines['top'].set_visible(False)
    ax_a.spines['right'].set_visible(False)

    # Subplot (b): Número de átomos lógicos
    ax_b = axes[0, 1]
    ax_b.set_facecolor('#ffffff')
    sorted_atoms = sorted(atom_counts.items())
    x_a = [str(k) for k, _ in sorted_atoms]
    y_a = [v for _, v in sorted_atoms]
    bars_a = ax_b.bar(x_a, y_a, width=0.5, color=COLOR_AQUA)
    for b, v in zip(bars_a, y_a):
        ax_b.text(b.get_x() + b.get_width()/2, v + 6, f"{v}\n({v/len(records)*100:.1f}%)",
                  ha='center', va='bottom', fontsize=8.5, color=COLOR_TEXT_PRIMARY, fontweight='bold')
    ax_b.set_title('(b) Variables Proposicionales (Átomos)', fontsize=11, fontweight='bold', color=COLOR_TEXT_PRIMARY, loc='left')
    ax_b.set_xlabel('Cantidad de átomos (variables)', fontsize=9, color=COLOR_TEXT_MUTED)
    ax_b.set_ylabel('Frecuencia', fontsize=9, color=COLOR_TEXT_MUTED)
    ax_b.set_ylim(0, 350)
    ax_b.grid(axis='y', linestyle='--', alpha=0.5, color=COLOR_GRAY_BORDER)
    ax_b.spines['top'].set_visible(False)
    ax_b.spines['right'].set_visible(False)

    # Subplot (c): Inyección de Ruido
    ax_c = axes[1, 0]
    ax_c.set_facecolor('#ffffff')
    noise_display = {
        -1: 'Sin distractor\n(Ergotts/Manual)',
        0: '0 distractores\n(Sintético puro)',
        1: '1 distractor\n(Ruido leve)',
        2: '2 distractores\n(Ruido moderado)'
    }
    noise_order = [-1, 0, 1, 2]
    x_n = [noise_display[k] for k in noise_order]
    y_n = [noise_counts.get(k, 0) for k in noise_order]
    bars_n = ax_c.bar(x_n, y_n, width=0.5, color=COLOR_ORANGE)
    for b, v in zip(bars_n, y_n):
        ax_c.text(b.get_x() + b.get_width()/2, v + 7, f"{v}\n({v/len(records)*100:.1f}%)",
                  ha='center', va='bottom', fontsize=8.5, color=COLOR_TEXT_PRIMARY, fontweight='bold')
    ax_c.set_title('(c) Oraciones de Ruido Inyectadas (Tarea Extract)', fontsize=11, fontweight='bold', color=COLOR_TEXT_PRIMARY, loc='left')
    ax_c.set_ylabel('Frecuencia', fontsize=9, color=COLOR_TEXT_MUTED)
    ax_c.set_ylim(0, 380)
    ax_c.grid(axis='y', linestyle='--', alpha=0.5, color=COLOR_GRAY_BORDER)
    ax_c.spines['top'].set_visible(False)
    ax_c.spines['right'].set_visible(False)

    # Subplot (d): Longitud del texto (Histograma con bins claros)
    ax_d = axes[1, 1]
    ax_d.set_facecolor('#ffffff')
    bins = np.linspace(15, 250, 15)
    n_counts, bin_edges, patches = ax_d.hist(word_counts, bins=bins, color=COLOR_VIOLET, edgecolor='#ffffff', linewidth=1.2)
    mean_w = np.mean(word_counts)
    median_w = np.median(word_counts)
    ax_d.axvline(mean_w, color='#191919', linestyle='--', linewidth=1.5, label=f'Media: {mean_w:.1f} palabras')
    ax_d.axvline(median_w, color='#ec4647', linestyle=':', linewidth=1.5, label=f'Mediana: {median_w:.0f} palabras')
    ax_d.set_title('(d) Longitud del Texto en Palabras', fontsize=11, fontweight='bold', color=COLOR_TEXT_PRIMARY, loc='left')
    ax_d.set_xlabel('Número de palabras en el argumento', fontsize=9, color=COLOR_TEXT_MUTED)
    ax_d.set_ylabel('Número de argumentos', fontsize=9, color=COLOR_TEXT_MUTED)
    ax_d.grid(axis='y', linestyle='--', alpha=0.5, color=COLOR_GRAY_BORDER)
    ax_d.spines['top'].set_visible(False)
    ax_d.spines['right'].set_visible(False)
    ax_d.legend(loc='upper right', frameon=True, facecolor='#ffffff', edgecolor=COLOR_GRAY_BORDER, fontsize=8.5)

    fig.suptitle('Complejidad Estructural y Parámetros del Conjunto de Test (N=705)',
                 fontsize=13, fontweight='bold', color=COLOR_TEXT_PRIMARY, y=0.99)

    plt.tight_layout()
    output_file = OUTPUT_DIR / '04_test_structural_complexity.png'
    plt.savefig(output_file, dpi=300)
    plt.close()
    print(f"Guardado: {output_file.name}")

# ==============================================================================
# 5. DASHBOARD RESUMEN EJECUTIVO (2x2 Multi-Panel para Tesis)
# ==============================================================================
def plot_summary_dashboard(records):
    fig = plt.figure(figsize=(15, 10))
    fig.patch.set_facecolor('#ffffff')

    gs = fig.add_gridspec(2, 2, hspace=0.34, wspace=0.36, left=0.18, right=0.96, top=0.91, bottom=0.08)

    # ---------------- Panel 1: Splits & Validez ----------------
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.set_facecolor('#ffffff')
    splits_order = ['ergotts_test', 'test_gen', 'test_fallacy_heldout', 'test_handwritten']
    split_short = ['Ergotts Test\n(NL real)', 'Test Gen\n(Sintético)', 'Heldout Fallacy\n(Falacias test)', 'Handwritten\n(Manual)']
    v_list = [sum(1 for r in records if r['split'] == s and r['kind'] == 'valid') for s in splits_order]
    inv_list = [sum(1 for r in records if r['split'] == s and r['kind'] == 'invalid') for s in splits_order]
    y = np.arange(len(splits_order))
    ax1.barh(y, v_list, height=0.55, color=COLOR_BLUE, label='Válido')
    ax1.barh(y, inv_list, height=0.55, left=v_list, color=COLOR_ORANGE, label='Inválido (Falaz)')
    for i, (v, inv) in enumerate(zip(v_list, inv_list)):
        tot = v + inv
        if tot > 15:
            ax1.text(tot + 6, i, f"N={tot}", va='center', fontsize=8.5, fontweight='bold', color=COLOR_TEXT_PRIMARY)
            if v > 15:
                ax1.text(v/2, i, f"{v}", va='center', ha='center', color='#ffffff', fontweight='bold', fontsize=8)
            if inv > 15:
                ax1.text(v + inv/2, i, f"{inv}", va='center', ha='center', color='#ffffff', fontweight='bold', fontsize=8)
        else:
            ax1.text(tot + 6, i, f"N={tot} ({v}v / {inv}inv)", va='center', fontsize=8.5, fontweight='bold', color=COLOR_TEXT_PRIMARY)
    ax1.set_yticks(y)
    ax1.set_yticklabels(split_short, fontsize=9)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 360)
    ax1.set_title('A. Composición por Partición y Validez', fontsize=11, fontweight='bold', loc='left')
    ax1.legend(loc='lower right', fontsize=8.5, frameon=True, edgecolor=COLOR_GRAY_BORDER)
    ax1.grid(axis='x', linestyle='--', alpha=0.4)
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)

    # ---------------- Panel 2: Dominios Principales ----------------
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_facecolor('#ffffff')
    d_counts = Counter(r['domain'] for r in records)
    top_domains = [
        ('General (Ergotts)', d_counts['general'], COLOR_BLUE),
        ('Law [Heldout]', d_counts['law'], COLOR_VIOLET),
        ('Chemistry [Heldout]', d_counts['chemistry'], COLOR_VIOLET),
        ('Otros 10 Dominios CNL', sum(v for k, v in d_counts.items() if k not in ['general', 'law', 'chemistry']), COLOR_AQUA)
    ]
    y_d = np.arange(len(top_domains))
    ax2.barh(y_d, [x[1] for x in top_domains], height=0.55, color=[x[2] for x in top_domains])
    for i, (name, val, col) in enumerate(top_domains):
        pct = val / len(records) * 100
        ax2.text(val + 5, i, f"{val} ({pct:.1f}%)", va='center', fontsize=8.5, fontweight='bold', color=COLOR_TEXT_PRIMARY)
    ax2.set_yticks(y_d)
    ax2.set_yticklabels([x[0] for x in top_domains], fontsize=9)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 390)
    ax2.set_title('B. Dominios Semánticos Clave', fontsize=11, fontweight='bold', loc='left')
    ax2.grid(axis='x', linestyle='--', alpha=0.4)
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)

    # ---------------- Panel 3: Falacias Heldout vs Vistas ----------------
    ax3 = fig.add_subplot(gs[1, 0])
    ax3.set_facecolor('#ffffff')
    inv_recs = [r for r in records if r.get('kind') == 'invalid' and r.get('fallacy_type')]
    f_counts = Counter(r['fallacy_type'] for r in inv_recs)
    n_held = f_counts['antecedent_weakening'] + f_counts['denying_a_conjunct']
    n_seen = sum(v for k, v in f_counts.items() if k not in ['antecedent_weakening', 'denying_a_conjunct'])

    f_summary = [
        ('Falacias Heldout (2 tipos)\nAntecedent Weak. & Denying Conj.', n_held, COLOR_VIOLET),
        ('Falacias Vistas (10 tipos)\nModus Ponens inv., Converse, etc.', n_seen, COLOR_ORANGE)
    ]
    y_f = np.arange(len(f_summary))
    ax3.barh(y_f, [x[1] for x in f_summary], height=0.5, color=[x[2] for x in f_summary])
    for i, (name, val, col) in enumerate(f_summary):
        pct = val / len(inv_recs) * 100
        ax3.text(val + 4, i, f"{val} args ({pct:.1f}%)", va='center', fontsize=8.5, fontweight='bold', color=COLOR_TEXT_PRIMARY)
    ax3.set_yticks(y_f)
    ax3.set_yticklabels([x[0] for x in f_summary], fontsize=8.5)
    ax3.invert_yaxis()
    ax3.set_xlim(0, 210)
    ax3.set_title('C. Catálogo de Falacias en Test (N=326)', fontsize=11, fontweight='bold', loc='left')
    ax3.grid(axis='x', linestyle='--', alpha=0.4)
    ax3.spines['top'].set_visible(False)
    ax3.spines['right'].set_visible(False)

    # ---------------- Panel 4: Premisas y Átomos ----------------
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.set_facecolor('#ffffff')
    p_cnts = Counter(len(r.get('premises_formal', [])) for r in records)
    x_vals = [1, 2, 3, 4]
    p_vals = [p_cnts.get(k, 0) for k in x_vals]
    bars = ax4.bar([f"{k} Premisas" for k in x_vals], p_vals, width=0.5, color=COLOR_BLUE)
    for b, val in zip(bars, p_vals):
        pct = val / len(records) * 100
        ax4.text(b.get_x() + b.get_width()/2, val + 7, f"{val}\n({pct:.1f}%)", ha='center', va='bottom', fontsize=8, fontweight='bold')
    ax4.set_title('D. Complejidad por Número de Premisas', fontsize=11, fontweight='bold', loc='left')
    ax4.set_ylim(0, 390)
    ax4.grid(axis='y', linestyle='--', alpha=0.4)
    ax4.spines['top'].set_visible(False)
    ax4.spines['right'].set_visible(False)

    fig.suptitle('Resumen Global de la Distribución del Conjunto de Test (N=705 Ejemplos)\nSistema Neurosimbólico de Formalización y Verificación Lógica',
                 fontsize=13, fontweight='bold', color=COLOR_TEXT_PRIMARY, y=0.98)

    output_file = OUTPUT_DIR / '00_test_distribution_dashboard.png'
    plt.savefig(output_file, dpi=300)
    plt.close()
    print(f"Guardado: {output_file.name}")

if __name__ == '__main__':
    plot_splits_and_validity(records)
    plot_fallacies_distribution(records)
    plot_domain_distribution(records)
    plot_structural_complexity(records)
    plot_summary_dashboard(records)
    print("\n¡Todas las visualizaciones estáticas se generaron exitosamente en 'visualizations/'!")

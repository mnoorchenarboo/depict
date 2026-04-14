"""
Generate explainability comparison figures (Fidelity, Reliability, Time)
including NBEATS-Intrinsic and Autoformer-Intrinsic baselines.
Saves PDFs to overleaf/Explainability/ and copies to Manuscript/ with 07. prefix.
"""

import sqlite3
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import shutil
import os

# ================== CONFIG ==================
DB_PATH = "./databases/results/explainability.db"
OUTPUT_DIR = "./overleaf/Explainability/"
MANUSCRIPT_DIR = "./Manuscript/"
os.makedirs(OUTPUT_DIR, exist_ok=True)

FONT_FAMILY = "Arial"
FONT_SIZE = 28

plt.rcParams.update({
    'font.family': FONT_FAMILY,
    'font.size': FONT_SIZE,
})

# Method colors and markers (extended with new baselines)
METHOD_STYLES = {
    'DEPICT':        {'color': '#E74C3C', 'marker': 'o', 'linewidth': 2.5},
    'TFT':           {'color': '#3498DB', 'marker': 's', 'linewidth': 2.5},
    'NBEATS':        {'color': '#9B59B6', 'marker': 'D', 'linewidth': 2.5},
    'Autoformer':    {'color': '#16A085', 'marker': 'P', 'linewidth': 2.5},
    'PatchTST':      {'color': '#8E44AD', 'marker': 'X', 'linewidth': 2.5},
    'iTransformer':  {'color': '#1ABC9C', 'marker': 'h', 'linewidth': 2.5},
    'LIME':          {'color': '#F39C12', 'marker': '^', 'linewidth': 2.5},
    'SHAP':          {'color': '#27AE60', 'marker': 'd', 'linewidth': 2.5},
}

DATASET_NAMES = {
    'cofactor_daily': 'COFACTOR',
    'education': 'Education',
    'food': 'Food service',
    'health': 'Medical clinic',
    'industrial': 'Industrial facility',
    'office': 'Office building',
    'residential': 'Residential',
    'retail': 'Retail store',
    'unicon': 'UNICON',
    'warehouse': 'Warehouse'
}


def load_explainability_data():
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query("""
        SELECT primary_use, method_name, config_name,
               temporal_fidelity, reliability, time_ms
        FROM results
    """, conn)
    conn.close()
    df['primary_use'] = df['primary_use'].map(lambda x: DATASET_NAMES.get(x, x))
    return df


def build_per_dataset_df(df):
    method_mappings = {
        'DEPICT':       df[df['method_name'] == 'DEPICT-Bias-NoRand-Gradient'],
        'TFT':          df[df['method_name'] == 'TFT-Intrinsic'],
        'NBEATS':       df[df['method_name'] == 'NBEATS-Intrinsic'],
        'Autoformer':   df[df['method_name'] == 'Autoformer-Intrinsic'],
        'PatchTST':     df[df['method_name'] == 'PatchTST-Gradient'],
        'iTransformer': df[df['method_name'] == 'iTransformer-Gradient'],
        'LIME':         df[df['method_name'].str.contains('LIME', na=False)],
        'SHAP':         df[df['method_name'].str.contains('SHAP', na=False)],
    }

    results = []
    for method_name, method_df in method_mappings.items():
        if len(method_df) > 0:
            dataset_avg = method_df.groupby('primary_use').agg({
                'temporal_fidelity': 'mean',
                'reliability': 'mean',
                'time_ms': 'mean'
            }).reset_index()
            dataset_avg['Method'] = method_name
            results.append(dataset_avg)

    return pd.concat(results, ignore_index=True)


def create_line_plot(per_dataset_df, metric, ylabel, filename):
    datasets = sorted(per_dataset_df['primary_use'].unique())
    method_names = ['DEPICT', 'TFT', 'NBEATS', 'Autoformer', 'PatchTST', 'iTransformer', 'LIME', 'SHAP']

    fig, ax = plt.subplots(figsize=(14, 7))

    for method in method_names:
        method_data = per_dataset_df[per_dataset_df['Method'] == method].sort_values('primary_use')
        if len(method_data) == 0:
            continue
        x_indices = [datasets.index(d) for d in method_data['primary_use'] if d in datasets]
        y_values = method_data.loc[method_data['primary_use'].isin(datasets), metric].values
        style = METHOD_STYLES[method]
        ax.plot(x_indices, y_values,
                color=style['color'],
                marker=style['marker'],
                linewidth=style['linewidth'],
                markersize=10,
                markeredgecolor='black',
                markeredgewidth=1.5,
                label=method)

    ax.set_xlabel('')
    ax.set_ylabel(ylabel, fontweight='bold', fontsize=FONT_SIZE * 0.95)
    ax.set_xticks(range(len(datasets)))
    ax.set_xticklabels(datasets, rotation=45, ha='right')
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.set_axisbelow(True)

    plt.tight_layout()
    out_path = os.path.join(OUTPUT_DIR, filename)
    plt.savefig(out_path, format='pdf', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {out_path}")
    return out_path


def create_standalone_legend(method_names):
    fig, ax = plt.subplots(figsize=(16, 1))
    ax.axis('off')
    handles = []
    for method in method_names:
        style = METHOD_STYLES[method]
        line, = ax.plot([], [],
                        color=style['color'],
                        marker=style['marker'],
                        linewidth=style['linewidth'],
                        markersize=10,
                        markeredgecolor='black',
                        markeredgewidth=1.5,
                        label=method)
        handles.append(line)
    ax.legend(handles=handles, loc='center', ncol=len(method_names),
              fontsize=FONT_SIZE, frameon=True, fancybox=True, shadow=True, framealpha=0.95)
    plt.tight_layout()
    out_path = os.path.join(OUTPUT_DIR, 'legend.pdf')
    plt.savefig(out_path, format='pdf', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {out_path}")
    return out_path


def print_summary_table(per_dataset_df):
    method_order = ['DEPICT', 'TFT', 'NBEATS', 'Autoformer', 'PatchTST', 'iTransformer', 'LIME', 'SHAP']
    print("\n" + "=" * 100)
    print("EXPLAINABILITY SUMMARY (aggregate across all datasets)")
    print("=" * 100)
    print(f"{'Method':<14} {'Fidelity':>10} {'Reliability':>12} {'Time_ms':>10}")
    print("-" * 100)
    overall = per_dataset_df.groupby('Method').agg({
        'temporal_fidelity': 'mean',
        'reliability': 'mean',
        'time_ms': 'mean'
    }).reset_index()
    for m in method_order:
        row = overall[overall['Method'] == m]
        if not row.empty:
            r = row.iloc[0]
            print(f"{m:<14} {r['temporal_fidelity']:>10.4f} {r['reliability']:>12.4f} {r['time_ms']:>10.1f}")
    print("=" * 100)


if __name__ == "__main__":
    df = load_explainability_data()
    per_dataset_df = build_per_dataset_df(df)

    method_names = ['DEPICT', 'TFT', 'NBEATS', 'Autoformer', 'PatchTST', 'iTransformer', 'LIME', 'SHAP']

    # Generate comparison plots
    fid_path = create_line_plot(per_dataset_df, 'temporal_fidelity', 'Fidelity',       'fidelity_comparison.pdf')
    rel_path = create_line_plot(per_dataset_df, 'reliability',        'Reliability',    'reliability_comparison.pdf')
    time_path = create_line_plot(per_dataset_df, 'time_ms',           'Computation Time', 'time_comparison.pdf')
    leg_path = create_standalone_legend(method_names)

    # Copy to Manuscript/ with 07. prefix
    for src, dst_name in [
        (fid_path,  '07.fidelity_comparison.pdf'),
        (rel_path,  '07.reliability_comparison.pdf'),
        (time_path, '07.time_comparison.pdf'),
        (leg_path,  '07.legend.pdf'),
    ]:
        dst = os.path.join(MANUSCRIPT_DIR, dst_name)
        shutil.copy2(src, dst)
        print(f"Copied -> {dst}")

    print_summary_table(per_dataset_df)
    print("\nDone!")

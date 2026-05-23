"""MMN Group Analysis — Grand Averages, Topomaps, and Per-Electrode Tables.

Loads individual *-ave.fif files from processed patients, computes grand
averages per group (healthy vs speech disorder), generates topographic maps
and per-electrode comparison tables as specified in ЭЭГ_анализ_MMN.docx.

Outputs:
  - HTML report with topomaps and tables
  - mmn_group_table.csv  (grand average per-electrode metrics)
  - mmn_raw_arrays.csv   (per-patient per-electrode values for downstream stats)

Usage:
    python group_analysis_mmn.py --input <dir_with_fif_files> --output <output_dir>
"""

import matplotlib
matplotlib.use('Agg')

import argparse
import csv
import io
import json
import logging
import sys
from datetime import datetime
from pathlib import Path

if sys.platform == 'win32':
    if sys.stdout and hasattr(sys.stdout, 'buffer'):
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8',
                                      errors='replace')
    if sys.stderr and hasattr(sys.stderr, 'buffer'):
        sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8',
                                      errors='replace')

import matplotlib.pyplot as plt
import mne
import numpy as np

# ── Constants ────────────────────────────────────────────────────────────────

# MMN measurement window (seconds)
MMN_TMIN = 0.1
MMN_TMAX = 0.25

# MMN types to analyse
MMN_TYPES = ('mmn_left', 'mmn_right', 'mmn_all')

# Target electrodes (ЭЭГ_анализ_MMN spec)
TARGET_ELECTRODES = ['F7', 'FT7', 'FC5', 'T7', 'TP7', 'CP5', 'P7', 'P3']

# Group-level channels (Tech Work Table 5.5)
GROUP_CHANNELS = [
    'F7', 'F3', 'Fz', 'F4', 'F8', 'FC5', 'FCz', 'FC6',
    'T7', 'C3', 'Cz', 'C4', 'T8', 'CP5', 'CPz', 'CP6',
    'P7', 'P3', 'Pz', 'P4', 'P8', 'PO3', 'POz', 'PO4', 'Oz',
]

# Individual report laterality grouping (Tech Work line 1622)
MMN_LEFT_FRONTAL = ['F3', 'C3']
MMN_CENTRAL = ['Fz', 'FCz', 'Cz']
MMN_RIGHT_FRONTAL = ['F4', 'C4']
MMN_REPORT_CHANNELS = MMN_LEFT_FRONTAL + MMN_CENTRAL + MMN_RIGHT_FRONTAL

# Group assignments (from MMN_report_two_groups.md appendix)
HEALTHY = {
    'INP0064', 'INP0089', 'INP0096', 'INP0101', 'INP0102', 'INP0103',
    'INP0104', 'INP0110', 'INP0115', 'INP0117', 'INP0131', 'INP0136',
    'INP0137', 'INP0152',
}
SPEECH_DISORDER = {
    'INP0054', 'INP0057', 'INP0100', 'INP0109', 'INP0113', 'INP0118',
    'INP0122', 'INP0123', 'INP0127', 'INP0129', 'INP0172',
}

# All conditions that may be present in individual .fif files
ALL_CONDITIONS = (
    'standard', 'deviant_left', 'deviant_right', 'deviant_all',
    'mmn_left', 'mmn_right', 'mmn_all',
)


# ── Logging ──────────────────────────────────────────────────────────────────

def setup_logging(log_dir):
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_file = log_dir / f'group_analysis_mmn_{timestamp}.log'

    logger = logging.getLogger('group_mmn')
    logger.setLevel(logging.DEBUG)
    logger.handlers.clear()

    fmt = logging.Formatter('%(asctime)s [%(levelname)s] %(message)s',
                            datefmt='%H:%M:%S')

    fh = logging.FileHandler(str(log_file), encoding='utf-8')
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    logger.info(f'Log file: {log_file}')
    return logger


# ── Data Loading ─────────────────────────────────────────────────────────────

def load_qc_status(input_dir, logger):
    """Load QC JSON files and return dict {patient_id: qc_pass}."""
    qc_files = sorted(Path(input_dir).glob('*_qc.json'))
    qc_status = {}
    for qc_path in qc_files:
        try:
            with open(str(qc_path), 'r', encoding='utf-8') as f:
                qc = json.load(f)
            pid = qc.get('patient_id', qc_path.stem.split('_')[0])
            qc_status[pid] = qc.get('qc_pass', True)
        except Exception:
            continue
    logger.info(f'Loaded QC for {len(qc_status)} patients '
                f'({sum(qc_status.values())} pass, '
                f'{sum(not v for v in qc_status.values())} fail)')
    return qc_status


def load_all_evokeds(input_dir, logger):
    """Load all *-ave.fif files and group by patient.

    Also loads QC status from *_qc.json files.

    Returns:
        patients: {patient_id: {condition: Evoked, ...}}
        groups:   {patient_id: 'healthy'|'disorder'}
        qc:       {patient_id: bool}
    """
    fif_files = sorted(Path(input_dir).glob('*-ave.fif'))
    if not fif_files:
        raise FileNotFoundError(f'No *-ave.fif files in {input_dir}')

    logger.info(f'Found {len(fif_files)} .fif files')

    qc_status = load_qc_status(input_dir, logger)

    patients = {}
    groups = {}
    qc = {}

    for fif_path in fif_files:
        name = fif_path.stem  # e.g. INP0089_посещение_5-ave
        pid = name.split('_')[0]

        if pid not in HEALTHY and pid not in SPEECH_DISORDER:
            logger.info(f'  {pid}: SKIPPED (not in healthy or disorder list)')
            continue

        qc_pass = qc_status.get(pid, True)  # default pass if no QC file
        if not qc_pass:
            logger.warning(f'  {pid}: QC FAIL — excluded from group analysis')
            continue

        try:
            evokeds = mne.read_evokeds(str(fif_path), verbose='WARNING')
        except Exception as e:
            logger.error(f'Failed to load {fif_path}: {e}')
            continue

        patient_data = {}
        for evk in evokeds:
            if evk.comment:
                patient_data[evk.comment] = evk

        patients[pid] = patient_data
        groups[pid] = 'healthy' if pid in HEALTHY else 'disorder'
        qc[pid] = qc_pass
        logger.info(f'  {pid}: {len(patient_data)} conditions, '
                    f'group={groups[pid]}, qc=PASS')

    return patients, groups, qc


# ── Grand Averaging ──────────────────────────────────────────────────────────

def compute_grand_averages(patients, groups, conditions, logger):
    """Compute grand averages per group for each condition.

    Returns: {group: {condition: Evoked}}
    """
    group_names = sorted(set(groups.values()))
    result = {g: {} for g in group_names}

    for cond in conditions:
        for group in group_names:
            group_pids = [pid for pid, g in groups.items() if g == group]
            evokeds_for_avg = []
            for pid in group_pids:
                if cond in patients[pid]:
                    evokeds_for_avg.append(patients[pid][cond])

            if not evokeds_for_avg:
                continue

            grand = mne.grand_average(evokeds_for_avg, interpolate_bads=True,
                                       drop_bads=False)
            grand.comment = f'{cond}_{group}'
            result[group][cond] = grand
            logger.debug(f'  {cond} [{group}]: {len(evokeds_for_avg)} patients')

    return result


# ── MMN Measurement ──────────────────────────────────────────────────────────

def measure_mmn(evoked, electrodes=None):
    """Measure MMN metrics in the 100-250ms window.

    4 metrics per Tech Work spec: mean amplitude, peak amplitude,
    peak latency, and 50% area latency.

    If electrodes is None, measure at all EEG channels.
    Returns: {channel: {'mean_amp', 'peak_amp', 'peak_lat', 'area_lat_50'}}
    """
    t_mask = (evoked.times >= MMN_TMIN) & (evoked.times <= MMN_TMAX)
    if not t_mask.any():
        return {}

    times_ms = evoked.times[t_mask] * 1000
    results = {}

    for ch_idx, ch_name in enumerate(evoked.ch_names):
        if evoked.get_channel_types()[ch_idx] != 'eeg':
            continue
        if electrodes is not None and ch_name not in electrodes:
            continue
        data_uv = evoked.data[ch_idx, t_mask] * 1e6
        # 50% area latency
        cumulative = np.cumsum(np.abs(data_uv))
        half_area = cumulative[-1] / 2.0
        area_idx = np.searchsorted(cumulative, half_area)
        area_lat = float(times_ms[min(area_idx, len(times_ms) - 1)])
        results[ch_name] = {
            'mean_amp': float(data_uv.mean()),
            'peak_amp': float(data_uv.min()),
            'peak_lat': float(times_ms[np.argmin(data_uv)]),
            'area_lat_50': area_lat,
        }

    return results


# ── Figures ──────────────────────────────────────────────────────────────────

def plot_three_panel_topomap(grand_avgs, mmn_type, param, title, logger):
    """Plot 3-panel topomap: Healthy | Disorder | Difference.

    param: 'mean_amp', 'peak_amp', or 'peak_lat'
    """
    has_healthy = 'healthy' in grand_avgs and mmn_type in grand_avgs['healthy']
    has_disorder = 'disorder' in grand_avgs and mmn_type in grand_avgs['disorder']

    if not has_healthy or not has_disorder:
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.text(0.5, 0.5, f'{title}: insufficient data',
                ha='center', va='center', fontsize=11)
        ax.axis('off')
        return fig

    evk_h = grand_avgs['healthy'][mmn_type]
    evk_d = grand_avgs['disorder'][mmn_type]

    t_mask_h = (evk_h.times >= MMN_TMIN) & (evk_h.times <= MMN_TMAX)
    t_mask_d = (evk_d.times >= MMN_TMIN) & (evk_d.times <= MMN_TMAX)

    def compute_electrode_values(evk, t_mask, param):
        values = np.zeros(len(evk.ch_names))
        for ch_idx in range(len(evk.ch_names)):
            if evk.get_channel_types()[ch_idx] != 'eeg':
                values[ch_idx] = 0
                continue
            data_uv = evk.data[ch_idx, t_mask] * 1e6
            if param == 'mean_amp':
                values[ch_idx] = data_uv.mean()
            elif param == 'peak_amp':
                values[ch_idx] = data_uv.min()
            elif param == 'peak_lat':
                values[ch_idx] = evk.times[t_mask][np.argmin(data_uv)] * 1000
        return values

    vals_h = compute_electrode_values(evk_h, t_mask_h, param)
    vals_d = compute_electrode_values(evk_d, t_mask_d, param)
    vals_diff = vals_h - vals_d

    # Shared colour limits for amp maps; separate for latency
    if param == 'peak_lat':
        vlim_group = (min(vals_h.min(), vals_d.min()),
                      max(vals_h.max(), vals_d.max()))
        vlim_diff = (vals_diff.min(), vals_diff.max())
    else:
        vmax = max(abs(vals_h).max(), abs(vals_d).max())
        vlim_group = (-vmax, vmax)
        vlim_diff = (-abs(vals_diff).max(), abs(vals_diff).max())

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    panel_data = [
        (vals_h, 'Healthy control', vlim_group),
        (vals_d, 'Speech disorders', vlim_group),
        (vals_diff, 'Difference (control - speech)', vlim_diff),
    ]

    for ax, (values, subtitle, vlim) in zip(axes, panel_data):
        try:
            mne.viz.plot_topomap(values * 1e-6, evk_h.info, axes=ax,
                                 show=False,
                                 vlim=(vlim[0] * 1e-6, vlim[1] * 1e-6))
        except Exception:
            try:
                mne.viz.plot_topomap(values, evk_h.info, axes=ax, show=False)
            except Exception as e:
                ax.text(0.5, 0.5, f'Topo unavailable:\n{e}',
                        ha='center', va='center', fontsize=8,
                        transform=ax.transAxes)
        ax.set_title(subtitle, fontsize=9)

    fig.suptitle(title, fontsize=12, fontweight='bold')
    fig.tight_layout()
    return fig


def plot_electrode_group_table(grand_avgs, mmn_type, electrodes, metric,
                               metric_label, title):
    """Per-electrode table: rows=electrodes, cols=Group_norm, Group_NOT_norm, delta.

    Matches the reviewer's example table format exactly.
    """
    has_h = 'healthy' in grand_avgs and mmn_type in grand_avgs['healthy']
    has_d = 'disorder' in grand_avgs and mmn_type in grand_avgs['disorder']

    if not has_h or not has_d:
        fig, ax = plt.subplots(figsize=(8, 2))
        ax.text(0.5, 0.5, f'{title}: insufficient data',
                ha='center', va='center', fontsize=11)
        ax.axis('off')
        return fig

    metrics_h = measure_mmn(grand_avgs['healthy'][mmn_type], electrodes)
    metrics_d = measure_mmn(grand_avgs['disorder'][mmn_type], electrodes)

    col_labels = [f'{mmn_type} {metric_label}',
                  'Group_norm', 'Group_NOT_norm', 'delta']
    cell_text = []

    sorted_chs = [ch for ch in electrodes if ch in metrics_h or ch in metrics_d]
    if not sorted_chs:
        sorted_chs = sorted(set(list(metrics_h.keys()) + list(metrics_d.keys())))

    for ch in sorted_chs:
        val_h = metrics_h.get(ch, {}).get(metric, float('nan'))
        val_d = metrics_d.get(ch, {}).get(metric, float('nan'))
        delta = val_h - val_d if not (np.isnan(val_h) or np.isnan(val_d)) else float('nan')
        cell_text.append([
            ch,
            f'{val_h:.2f}' if not np.isnan(val_h) else '—',
            f'{val_d:.2f}' if not np.isnan(val_d) else '—',
            f'{delta:.2f}' if not np.isnan(delta) else '—',
        ])

    n_rows = len(cell_text)
    fig_h = max(3.0, 0.3 * n_rows + 2.0)
    fig, ax = plt.subplots(figsize=(10, fig_h))
    ax.axis('off')
    ax.set_title(title, fontsize=11, fontweight='bold', pad=12)

    table = ax.table(cellText=cell_text, colLabels=col_labels,
                     colColours=['#d0d0d0'] * len(col_labels),
                     loc='center', cellLoc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1.0, 1.2)

    fig.tight_layout()
    return fig


def plot_tech_work_group_table(grand_avgs, mmn_type, title):
    """Tech Work Table 5.5 format: laterality-grouped group comparison.

    Rows: mean amp, peak amp, peak lat, area lat 50%
    Cols: channels grouped as left/central/right frontal + Cluster,
          each split into norm/not_norm sub-columns.
    """
    has_h = 'healthy' in grand_avgs and mmn_type in grand_avgs['healthy']
    has_d = 'disorder' in grand_avgs and mmn_type in grand_avgs['disorder']

    if not has_h or not has_d:
        fig, ax = plt.subplots(figsize=(8, 2))
        ax.text(0.5, 0.5, f'{title}: insufficient data',
                ha='center', va='center', fontsize=11)
        ax.axis('off')
        return fig

    metrics_h = measure_mmn(grand_avgs['healthy'][mmn_type], MMN_REPORT_CHANNELS)
    metrics_d = measure_mmn(grand_avgs['disorder'][mmn_type], MMN_REPORT_CHANNELS)

    channels = MMN_REPORT_CHANNELS
    metric_rows = [
        ('Mean amp (uV)', 'mean_amp'),
        ('Peak amp (uV)', 'peak_amp'),
        ('Peak lat (ms)', 'peak_lat'),
        ('Area lat 50% (ms)', 'area_lat_50'),
    ]

    # Compute cluster average
    def cluster_avg(metrics_dict, key):
        vals = [metrics_dict[ch][key] for ch in channels if ch in metrics_dict]
        return np.mean(vals) if vals else float('nan')

    # Build table: 2 sub-columns per channel (norm, not_norm)
    col_labels = ['']
    for ch in channels:
        col_labels.extend([f'{ch} norm', f'{ch} disor.'])
    col_labels.extend(['Cluster norm', 'Cluster disor.'])

    cell_text = []
    for label, key in metric_rows:
        row = [label]
        for ch in channels:
            vh = metrics_h.get(ch, {}).get(key, float('nan'))
            vd = metrics_d.get(ch, {}).get(key, float('nan'))
            fmt = '{:.0f}' if 'lat' in key else '{:.2f}'
            row.append(fmt.format(vh) if not np.isnan(vh) else '—')
            row.append(fmt.format(vd) if not np.isnan(vd) else '—')
        # Cluster
        ch_val = cluster_avg(metrics_h, key)
        cd_val = cluster_avg(metrics_d, key)
        fmt = '{:.0f}' if 'lat' in key else '{:.2f}'
        row.append(fmt.format(ch_val) if not np.isnan(ch_val) else '—')
        row.append(fmt.format(cd_val) if not np.isnan(cd_val) else '—')
        cell_text.append(row)

    n_cols = len(col_labels)
    fig_w = max(16, 1.2 * n_cols)
    fig, ax = plt.subplots(figsize=(fig_w, 4))
    ax.axis('off')
    ax.set_title(title, fontsize=11, fontweight='bold', pad=12)

    table = ax.table(cellText=cell_text, colLabels=col_labels,
                     colColours=['#d0d0d0'] * n_cols,
                     loc='center', cellLoc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(6)
    table.scale(1.0, 1.3)

    fig.tight_layout()
    return fig


# ── CSV Export ───────────────────────────────────────────────────────────────

def export_group_table(grand_avgs, output_path, logger):
    """Export per-electrode MMN metrics from grand averages to CSV."""
    with open(str(output_path), 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['Group', 'MMN_Type', 'Electrode',
                         'Mean_Amplitude_uV', 'Peak_Amplitude_uV',
                         'Peak_Latency_ms', 'Area_Latency_50pct_ms'])

        for group in ('healthy', 'disorder'):
            if group not in grand_avgs:
                continue
            for mmn_type in MMN_TYPES:
                if mmn_type not in grand_avgs[group]:
                    continue
                evk = grand_avgs[group][mmn_type]
                metrics = measure_mmn(evk)
                for ch in sorted(metrics.keys()):
                    m = metrics[ch]
                    writer.writerow([
                        group, mmn_type, ch,
                        f'{m["mean_amp"]:.4f}',
                        f'{m["peak_amp"]:.4f}',
                        f'{m["peak_lat"]:.1f}',
                        f'{m["area_lat_50"]:.1f}',
                    ])

    logger.info(f'Group table saved: {output_path}')


def export_raw_arrays(patients, groups, output_path, logger):
    """Export per-patient, per-electrode MMN metrics for all electrodes.

    This is the raw data array requested in ЭЭГ_анализ_MMN spec point 3:
    per-electrode values for each participant, enabling downstream stats.
    """
    with open(str(output_path), 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['Patient_ID', 'Group', 'MMN_Type', 'Electrode',
                         'Mean_Amplitude_uV', 'Peak_Amplitude_uV',
                         'Peak_Latency_ms', 'Area_Latency_50pct_ms'])

        for pid in sorted(patients.keys()):
            group = groups[pid]
            for mmn_type in MMN_TYPES:
                if mmn_type not in patients[pid]:
                    continue
                metrics = measure_mmn(patients[pid][mmn_type])
                for ch in sorted(metrics.keys()):
                    m = metrics[ch]
                    writer.writerow([
                        pid, group, mmn_type, ch,
                        f'{m["mean_amp"]:.4f}',
                        f'{m["peak_amp"]:.4f}',
                        f'{m["peak_lat"]:.1f}',
                        f'{m["area_lat_50"]:.1f}',
                    ])

    logger.info(f'Raw arrays CSV saved: {output_path}')


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description='MMN Group Analysis — Grand Averages, Topomaps, and '
                    'Per-Electrode Tables')
    parser.add_argument('--input', required=True,
                        help='Directory containing *-ave.fif files')
    parser.add_argument('--output', required=True,
                        help='Output directory for group report and CSVs')
    args = parser.parse_args()

    mne.set_log_level('WARNING')

    script_dir = Path(__file__).resolve().parent
    logger = setup_logging(script_dir / 'logs')
    logger.info('=' * 60)
    logger.info('MMN Group Analysis')
    logger.info('=' * 60)

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── 1. Load data (QC-filtered) ────────────────────────────────────
    logger.info('Loading individual evokeds...')
    patients, groups, qc = load_all_evokeds(args.input, logger)

    group_counts = {}
    for g in groups.values():
        group_counts[g] = group_counts.get(g, 0) + 1
    logger.info(f'Groups: {group_counts}')

    if len(patients) < 2:
        logger.error('Need at least 2 patients for group analysis')
        sys.exit(1)

    # ── 2. Grand averages ───────────────────────────────────────────────
    logger.info('Computing grand averages...')
    grand_avgs = compute_grand_averages(patients, groups, ALL_CONDITIONS,
                                         logger)

    # ── 3. Export CSVs ──────────────────────────────────────────────────
    export_group_table(grand_avgs, output_dir / 'mmn_group_table.csv', logger)
    export_raw_arrays(patients, groups, output_dir / 'mmn_raw_arrays.csv',
                      logger)

    # ── 4. Generate report ──────────────────────────────────────────────
    logger.info('Generating group report...')
    report = mne.Report(title='MMN Group Analysis: Healthy vs Speech Disorders',
                        verbose='WARNING')

    # Section A: Topographic maps (spec point 1)
    # 3 MMN types × 3 parameters = 9 sets of 3-panel topomaps
    param_labels = {
        'mean_amp': 'Mean amplitude',
        'peak_amp': 'Peak amplitude',
        'peak_lat': 'Peak latency',
    }
    for mmn_type in MMN_TYPES:
        for param, plabel in param_labels.items():
            fig = plot_three_panel_topomap(
                grand_avgs, mmn_type, param,
                f'{mmn_type}: {plabel}', logger)
            report.add_figure(fig,
                              title=f'{mmn_type} — {plabel} topomap',
                              tags=('topomap', mmn_type))
            plt.close(fig)

    # Section A2: Tech Work group table (laterality, 4 metrics, cluster)
    for mmn_type in MMN_TYPES:
        fig = plot_tech_work_group_table(
            grand_avgs, mmn_type,
            f'{mmn_type} — Group comparison (Tech Work format)')
        report.add_figure(fig,
                          title=f'{mmn_type} — Tech Work group table',
                          tags=('table', mmn_type, 'tech-work'))
        plt.close(fig)

    # Section B: Per-electrode tables — all electrodes (spec point 2)
    for mmn_type in MMN_TYPES:
        # Get all EEG channel names from grand average
        all_chs = []
        for group in ('healthy', 'disorder'):
            if group in grand_avgs and mmn_type in grand_avgs[group]:
                evk = grand_avgs[group][mmn_type]
                all_chs = [ch for ch_idx, ch in enumerate(evk.ch_names)
                           if evk.get_channel_types()[ch_idx] == 'eeg']
                break

        for metric, mlabel in [('mean_amp', 'Mean amplitude'),
                               ('peak_amp', 'Peak amplitude'),
                               ('peak_lat', 'Peak latency'),
                               ('area_lat_50', 'Area latency 50%')]:
            fig = plot_electrode_group_table(
                grand_avgs, mmn_type, all_chs, metric, mlabel,
                f'{mmn_type} — {mlabel} (all electrodes)')
            report.add_figure(fig,
                              title=f'{mmn_type} — {mlabel} (all electrodes)',
                              tags=('table', mmn_type, 'all-electrodes'))
            plt.close(fig)

    # Section C: Per-electrode tables — target electrodes (spec point 2)
    for mmn_type in MMN_TYPES:
        for metric, mlabel in [('mean_amp', 'Mean amplitude'),
                               ('peak_amp', 'Peak amplitude'),
                               ('peak_lat', 'Peak latency'),
                               ('area_lat_50', 'Area latency 50%')]:
            fig = plot_electrode_group_table(
                grand_avgs, mmn_type, TARGET_ELECTRODES, metric, mlabel,
                f'{mmn_type} — {mlabel} (target electrodes)')
            report.add_figure(fig,
                              title=f'{mmn_type} — {mlabel} (target)',
                              tags=('table', mmn_type, 'target-electrodes'))
            plt.close(fig)

    # Save report
    report_path = output_dir / 'mmn_group_report.html'
    report.save(str(report_path), overwrite=True, open_browser=False,
                verbose='WARNING')
    logger.info(f'Report saved: {report_path}')
    logger.info('Done.')


if __name__ == '__main__':
    main()

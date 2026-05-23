"""MMN (Mismatch Negativity) EEG Processing Pipeline.

Processes BrainVision EEG files through ICA artifact removal, epoching,
ERP averaging, and MMN difference wave computation. Generates a self-contained
HTML report per patient using MNE-Python.

Usage:
    python process_mmn.py --input <patient_folder_or_vhdr> --output <output_dir>
"""

import matplotlib
matplotlib.use('Agg')

import argparse
import io
import json
import logging
import re
import sys
from datetime import datetime
from pathlib import Path

# Fix Windows console encoding for Russian/Unicode text
if sys.stdout and hasattr(sys.stdout, 'buffer'):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8',
                                  errors='replace')
if sys.stderr and hasattr(sys.stderr, 'buffer'):
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8',
                                  errors='replace')

import matplotlib.pyplot as plt
import mne
import numpy as np
from mne.preprocessing import ICA

# ── Constants ────────────────────────────────────────────────────────────────

FILTER_L_FREQ = 0.1
FILTER_H_FREQ = 30.0
RESAMPLE_FREQ = 256
ICA_N_COMPONENTS = 20
ICA_METHOD = 'fastica'
ICA_MAX_ITER = 1000
EPOCH_TMIN = -0.1
EPOCH_TMAX = 0.4
BASELINE = (-0.1, 0)
EPOCH_REJECT = dict(eeg=150e-6)  # 150 uV peak-to-peak amplitude threshold
MONTAGE_NAME = 'standard_1020'

# MMN measurement window (seconds) — peak values at 100-250ms (Tech Work §6)
MMN_TMIN = 0.1
MMN_TMAX = 0.25

# Target electrodes for per-electrode tables (from ЭЭГ_анализ_MMN spec)
TARGET_ELECTRODES = ['F7', 'FT7', 'FC5', 'T7', 'TP7', 'CP5', 'P7', 'P3']

# Individual report channels grouped by laterality (Tech Work Table, line 1622)
MMN_LEFT_FRONTAL = ['F3', 'C3']
MMN_CENTRAL = ['Fz', 'FCz', 'Cz']
MMN_RIGHT_FRONTAL = ['F4', 'C4']
MMN_REPORT_CHANNELS = MMN_LEFT_FRONTAL + MMN_CENTRAL + MMN_RIGHT_FRONTAL

# QC thresholds (Tech Work §6)
QC_MAX_EPOCH_REJECT_PCT = 25    # >25% rejected epochs → QC fail
QC_MAX_MISSING_TARGET_CHS = 2   # ≥2 target channels missing → QC fail
QC_MAX_RAW_ARTIFACT_PCT = 15    # >15% raw segments with artifacts → QC fail

# Event code substrings to match in BrainVision annotations
EVENT_MAP = {
    '161': 'standard',
    '162': 'deviant_left',
    '163': 'deviant_right',
}

# ── Logging ──────────────────────────────────────────────────────────────────

def setup_logging(log_dir, patient_id):
    """Configure logging to console and file."""
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_file = log_dir / f'{patient_id}_{timestamp}.log'

    logger = logging.getLogger(f'mmn_{patient_id}')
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

# ── File Discovery ───────────────────────────────────────────────────────────

def discover_vhdr_files(input_path):
    """Find .vhdr files in the input path."""
    p = Path(input_path)
    if p.is_file() and p.suffix.lower() == '.vhdr':
        return [p]
    if p.is_dir():
        files = sorted(p.rglob('*.vhdr'))
        if not files:
            raise FileNotFoundError(f'No .vhdr files found in {p}')
        return files
    raise FileNotFoundError(f'Input path does not exist: {p}')


def extract_patient_id(vhdr_path):
    """Extract patient ID (e.g., INP0089) from filename."""
    match = re.search(r'(INP\d{4}(?:_RNS\d+)?)', vhdr_path.name)
    if match:
        return match.group(1)
    return vhdr_path.stem.split('_')[0]


def extract_visit_info(vhdr_path):
    """Extract visit info from directory structure for output naming."""
    for parent in vhdr_path.parents:
        name = parent.name
        if 'посещение' in name.lower() or 'визит' in name.lower():
            return name.replace(' ', '_')
    return 'visit_unknown'

# ── Channel Preparation ─────────────────────────────────────────────────────

def prepare_channels(raw, logger):
    """Set channel types and drop non-EEG channels."""
    ch_names = raw.ch_names
    logger.info(f'Channels ({len(ch_names)}): {ch_names}')
    logger.info(f'Sampling rate: {raw.info["sfreq"]} Hz')
    logger.info(f'Duration: {raw.times[-1]:.1f} s')

    # Set EOG channel type
    if 'EOG' in ch_names:
        raw.set_channel_types({'EOG': 'eog'})
        logger.info('Set EOG channel type to eog')
    else:
        logger.warning('No EOG channel found — will use Fp1 as proxy')

    # Drop BIP1 if present (not an EEG channel)
    if 'BIP1' in ch_names:
        raw.drop_channels(['BIP1'])
        logger.info('Dropped BIP1 channel')

    # Set montage (M1/M2 not in standard_1020, so ignore missing)
    montage = mne.channels.make_standard_montage(MONTAGE_NAME)
    raw.set_montage(montage, on_missing='ignore')
    logger.info(f'Set {MONTAGE_NAME} montage')

    return raw


# ── Bad Channel Detection ──────────────────────────────────────────────────

def detect_bad_channels(raw, logger):
    """Detect bad EEG channels using variance and per-segment amplitude.

    Two criteria:
      1. Robust z-score on per-channel variance (z > 5 = noisy, var < 1% median = flat)
      2. Channels exceeding ±150 µV in >50% of 1-second segments

    Detected channels are added to raw.info['bads'].
    """
    eeg_picks = mne.pick_types(raw.info, eeg=True, exclude=[])
    all_eeg_names = [raw.ch_names[i] for i in eeg_picks]
    all_data = raw.get_data(picks=eeg_picks)

    # Only check channels with montage positions (needed for interpolation)
    valid_mask = [np.any(raw.info['chs'][p]['loc'][:3] != 0) for p in eeg_picks]
    eeg_ch_names = [ch for ch, v in zip(all_eeg_names, valid_mask) if v]
    data = all_data[valid_mask]

    if not eeg_ch_names:
        logger.info('No channels with montage positions to check')
        return []

    bad_chs = set()

    # --- Method 1: Variance-based (persistently noisy or flat) ---
    ch_var = np.var(data, axis=1)
    median_var = np.median(ch_var)
    mad_var = np.median(np.abs(ch_var - median_var))

    if mad_var > 0:
        z_scores = 0.6745 * (ch_var - median_var) / mad_var
        for i, ch in enumerate(eeg_ch_names):
            if z_scores[i] > 5.0:
                bad_chs.add(ch)
                logger.info(f'  Bad channel (high variance): {ch} '
                            f'(z={z_scores[i]:.1f})')
            elif ch_var[i] < median_var * 0.01:
                bad_chs.add(ch)
                logger.info(f'  Bad channel (flat): {ch}')

    # --- Method 2: Segment-based (channels spiking in >50% of segments) ---
    sfreq = raw.info['sfreq']
    segment_len = int(sfreq)
    n_segments = data.shape[1] // segment_len
    threshold = 150e-6

    if n_segments > 0:
        seg_data = data[:, :n_segments * segment_len].reshape(
            len(eeg_ch_names), n_segments, segment_len)
        exceeds = np.any(np.abs(seg_data) > threshold, axis=2)
        bad_pct = exceeds.mean(axis=1) * 100

        for i, ch in enumerate(eeg_ch_names):
            if ch in bad_chs:
                continue
            if bad_pct[i] > 50:
                bad_chs.add(ch)
                logger.info(f'  Bad channel (>50% segments artifacted): {ch} '
                            f'({bad_pct[i]:.0f}%)')

    bad_list = sorted(bad_chs)
    if bad_list:
        raw.info['bads'] = list(set(raw.info.get('bads', []) + bad_list))
        logger.warning(f'Bad channels detected ({len(bad_list)}): {bad_list}')
    else:
        logger.info('No bad channels detected')

    return bad_list


# ── Event Mapping ────────────────────────────────────────────────────────────

def build_event_id(annotations_event_id):
    """Map BrainVision annotations to our condition names.

    BrainVision annotations appear as 'Stimulus/s161' or similar.
    We match the numeric code substring to our EVENT_MAP.
    """
    event_id = {}
    for annot_key, annot_val in annotations_event_id.items():
        for code, condition in EVENT_MAP.items():
            if code in annot_key:
                event_id[condition] = annot_val
                break
    return event_id

# ── Patient Info Lookup ───────────────────────────────────────────────────────

def lookup_patient_info(patient_id, script_dir):
    """Look up patient age, sex, diagnosis from Filename_to_patientdata.xlsx.

    Returns dict with keys: age (float or None), sex (str or None),
    diagnosis (str or None), age_group ('child'|'adult'|'unknown').
    """
    info = {'age': None, 'sex': None, 'diagnosis': None, 'age_group': 'unknown'}
    xlsx_path = script_dir / 'Filename_to_patientdata.xlsx'
    if not xlsx_path.exists():
        return info
    try:
        import openpyxl
        wb = openpyxl.load_workbook(str(xlsx_path), read_only=True)
        ws = wb.active
        for row in ws.iter_rows(min_row=2, values_only=True):
            if row[0] and str(row[0]).strip() == patient_id:
                # Column order: ID, Name, Sex, Age, Diagnosis
                info['sex'] = str(row[2]).strip() if row[2] else None
                if row[3] is not None:
                    age_str = str(row[3]).replace(',', '.')
                    try:
                        info['age'] = float(age_str)
                    except ValueError:
                        pass
                info['diagnosis'] = str(row[4]).strip() if row[4] else None
                break
        wb.close()
    except Exception:
        pass

    if info['age'] is not None:
        info['age_group'] = 'child' if info['age'] < 18 else 'adult'

    return info


# ── Per-Electrode MMN Tables ─────────────────────────────────────────────────

def measure_mmn_per_electrode(evoked):
    """Measure MMN metrics at each EEG electrode in the 100-250ms window.

    4 metrics per Tech Work spec: mean amplitude, peak amplitude,
    peak latency, and 50% area latency.

    Returns dict: {channel: {'mean_amp', 'peak_amp', 'peak_lat', 'area_lat_50'}}
    """
    t_mask = (evoked.times >= MMN_TMIN) & (evoked.times <= MMN_TMAX)
    if not t_mask.any():
        return {}
    times_ms = evoked.times[t_mask] * 1000
    results = {}
    for ch_idx, ch_name in enumerate(evoked.ch_names):
        if evoked.get_channel_types()[ch_idx] != 'eeg':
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


def plot_electrode_table(metrics, title, target_chs=None):
    """Create a matplotlib figure with a per-electrode metrics table.

    Rows for target_chs are highlighted. If target_chs is None, no highlighting.
    """
    if not metrics:
        fig, ax = plt.subplots(figsize=(8, 2))
        ax.text(0.5, 0.5, f'{title}: no data', ha='center', va='center')
        ax.axis('off')
        return fig

    col_labels = ['Electrode', 'Mean amp (uV)', 'Peak amp (uV)',
                  'Peak lat (ms)', 'Area lat 50% (ms)']
    cell_text = []
    cell_colors = []

    sorted_chs = sorted(metrics.keys())
    for ch in sorted_chs:
        m = metrics[ch]
        row = [ch, f'{m["mean_amp"]:.2f}', f'{m["peak_amp"]:.2f}',
               f'{m["peak_lat"]:.0f}', f'{m["area_lat_50"]:.0f}']
        cell_text.append(row)
        is_target = target_chs and ch in target_chs
        bg = '#d4edda' if is_target else 'white'
        cell_colors.append([bg] * len(row))

    n_rows = len(cell_text)
    fig_h = max(4.0, 0.3 * n_rows + 2.0)
    fig, ax = plt.subplots(figsize=(12, fig_h))
    ax.axis('off')
    ax.set_title(title, fontsize=11, fontweight='bold', pad=12)

    table = ax.table(cellText=cell_text, colLabels=col_labels,
                     cellColours=cell_colors,
                     colColours=['#d0d0d0'] * len(col_labels),
                     loc='center', cellLoc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1.0, 1.2)

    if target_chs:
        ax.text(0.01, 0.01, 'Green = target electrodes (F7, FT7, FC5, T7, '
                'TP7, CP5, P7, P3)',
                transform=ax.transAxes, fontsize=7, va='bottom')

    fig.tight_layout()
    return fig


def plot_mmn_laterality_table(metrics, mmn_name):
    """Create the Tech Work individual report table grouped by laterality.

    Layout: MMN left frontal (F3, C3) | MMN central (Fz, FCz, Cz) |
            MMN right frontal (F4, C4)
    4 metrics: mean amp, peak amp, peak lat, area lat 50%
    """
    metric_labels = ['Mean amp (uV)', 'Peak amp (uV)',
                     'Peak lat (ms)', 'Area lat 50% (ms)']
    metric_keys = ['mean_amp', 'peak_amp', 'peak_lat', 'area_lat_50']
    all_chs = MMN_LEFT_FRONTAL + MMN_CENTRAL + MMN_RIGHT_FRONTAL

    col_labels = [''] + all_chs
    cell_text = []
    cell_colors = []

    # Header row with group labels
    header = ['']
    header_colors = ['#d0d0d0']
    for ch in all_chs:
        if ch in MMN_LEFT_FRONTAL:
            header.append('Left frontal')
            header_colors.append('#cce5ff')
        elif ch in MMN_CENTRAL:
            header.append('Central')
            header_colors.append('#d4edda')
        else:
            header.append('Right frontal')
            header_colors.append('#fff3cd')
    cell_text.append(header)
    cell_colors.append(header_colors)

    for label, key in zip(metric_labels, metric_keys):
        row = [label]
        row_colors = ['#d0d0d0']
        for ch in all_chs:
            if ch in metrics:
                val = metrics[ch][key]
                if key in ('peak_lat', 'area_lat_50'):
                    row.append(f'{val:.0f}')
                else:
                    row.append(f'{val:.2f}')
            else:
                row.append('—')
            if ch in MMN_LEFT_FRONTAL:
                row_colors.append('#e8f4fd')
            elif ch in MMN_CENTRAL:
                row_colors.append('#eaf5ea')
            else:
                row_colors.append('#fff8e1')
        cell_text.append(row)
        cell_colors.append(row_colors)

    fig, ax = plt.subplots(figsize=(12, 3.5))
    ax.axis('off')
    ax.set_title(f'{mmn_name} — Individual profile (Tech Work format)',
                 fontsize=11, fontweight='bold', pad=12)

    table = ax.table(cellText=cell_text, colLabels=col_labels,
                     cellColours=cell_colors,
                     colColours=['#d0d0d0'] * len(col_labels),
                     loc='center', cellLoc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.0, 1.4)

    fig.tight_layout()
    return fig


# ── QC Checks (Tech Work §6) ────────────────────────────────────────────────

def compute_raw_artifact_pct(raw, logger):
    """Estimate percentage of 1-second raw data segments with artifacts.

    A segment is artifacted when >10% of non-bad EEG channels exceed
    ±150 µV (minimum 2 channels). This prevents isolated noisy channels
    from inflating the metric — only widespread artifacts are counted.
    """
    eeg_picks = mne.pick_types(raw.info, eeg=True, exclude='bads')
    data = raw.get_data(picks=eeg_picks)
    n_channels = data.shape[0]
    sfreq = raw.info['sfreq']
    segment_len = int(sfreq)
    n_segments = data.shape[1] // segment_len

    if n_segments == 0 or n_channels == 0:
        return 0.0

    threshold = 150e-6
    min_bad_chs = max(2, int(np.ceil(n_channels * 0.10)))

    seg_data = data[:, :n_segments * segment_len].reshape(
        n_channels, n_segments, segment_len)
    exceeds = np.any(np.abs(seg_data) > threshold, axis=2)
    n_bad_chs_per_seg = exceeds.sum(axis=0)
    bad_segments = int((n_bad_chs_per_seg >= min_bad_chs).sum())

    pct = (bad_segments / n_segments) * 100
    logger.info(f'  Raw artifact estimate: {bad_segments}/{n_segments} '
                f'segments ({pct:.1f}%) '
                f'[>={min_bad_chs}/{n_channels} channels criterion]')
    return pct


def run_qc_checks(raw, epochs, n_dropped, patient_id, logger,
                   bad_channels=None):
    """Run QC checks per Tech Work §6 criteria.

    Returns dict with qc_pass (bool) and individual check results.
    """
    qc = {
        'patient_id': patient_id,
        'qc_pass': True,
        'checks': {},
    }

    if bad_channels:
        qc['bad_channels_detected'] = bad_channels
        qc['n_bad_channels'] = len(bad_channels)

    # Check 1: Epoch rejection rate
    total = len(epochs) + n_dropped
    reject_pct = (n_dropped / total * 100) if total > 0 else 0
    ch1_pass = reject_pct <= QC_MAX_EPOCH_REJECT_PCT
    qc['checks']['epoch_reject_pct'] = {
        'value': round(reject_pct, 1),
        'threshold': QC_MAX_EPOCH_REJECT_PCT,
        'pass': ch1_pass,
    }
    if not ch1_pass:
        qc['qc_pass'] = False
        logger.warning(f'  QC FAIL: epoch rejection {reject_pct:.1f}% '
                       f'> {QC_MAX_EPOCH_REJECT_PCT}%')
    else:
        logger.info(f'  QC PASS: epoch rejection {reject_pct:.1f}%')

    # Check 2: Target channels present
    missing = [ch for ch in MMN_REPORT_CHANNELS
               if ch not in epochs.ch_names]
    ch2_pass = len(missing) < QC_MAX_MISSING_TARGET_CHS
    qc['checks']['missing_target_channels'] = {
        'missing': missing,
        'count': len(missing),
        'threshold': QC_MAX_MISSING_TARGET_CHS,
        'pass': ch2_pass,
    }
    if not ch2_pass:
        qc['qc_pass'] = False
        logger.warning(f'  QC FAIL: {len(missing)} target channels missing: '
                       f'{missing}')
    else:
        logger.info(f'  QC PASS: {len(missing)} target channels missing')

    # Check 3: Raw data artifact percentage
    artifact_pct = compute_raw_artifact_pct(raw, logger)
    ch3_pass = artifact_pct <= QC_MAX_RAW_ARTIFACT_PCT
    qc['checks']['raw_artifact_pct'] = {
        'value': round(artifact_pct, 1),
        'threshold': QC_MAX_RAW_ARTIFACT_PCT,
        'pass': ch3_pass,
    }
    if not ch3_pass:
        qc['qc_pass'] = False
        logger.warning(f'  QC FAIL: raw artifact {artifact_pct:.1f}% '
                       f'> {QC_MAX_RAW_ARTIFACT_PCT}%')
    else:
        logger.info(f'  QC PASS: raw artifact {artifact_pct:.1f}%')

    status = 'PASS' if qc['qc_pass'] else 'FAIL'
    logger.info(f'  QC RESULT: {status}')
    return qc


# ── Post-Processing Validation ───────────────────────────────────────────────

# Normative thresholds by age group, with literature references.
#
# Each dict maps: parameter -> (normal_range, warning_range)
# where ranges are (low, high) inclusive.

NORMS = {
    'child': {
        'mmn_amp_normal':    (-8.0, -0.3),
        'mmn_amp_warn':      (-12.0, -0.1),
        'mmn_lat_normal':    (100, 300),
        'mmn_lat_warn':      (80, 350),
        'erp_amp_max':       25.0,
        'min_epochs':        50,
        'baseline_max':      0.5,
        'reject_warn':       30,
        'reject_fail':       50,
    },
    'adult': {
        'mmn_amp_normal':    (-5.0, -0.5),
        'mmn_amp_warn':      (-8.0, -0.2),
        'mmn_lat_normal':    (100, 250),
        'mmn_lat_warn':      (80, 300),
        'erp_amp_max':       20.0,
        'min_epochs':        100,
        'baseline_max':      0.5,
        'reject_warn':       30,
        'reject_fail':       50,
    },
    'unknown': {
        # Conservative: union of child + adult ranges
        'mmn_amp_normal':    (-8.0, -0.3),
        'mmn_amp_warn':      (-12.0, -0.1),
        'mmn_lat_normal':    (100, 300),
        'mmn_lat_warn':      (80, 350),
        'erp_amp_max':       25.0,
        'min_epochs':        50,
        'baseline_max':      0.5,
        'reject_warn':       30,
        'reject_fail':       50,
    },
}

FRONTOCENTRAL_CHS = ['Fz', 'FCz', 'Cz', 'F3', 'F4', 'FC1', 'FC2']

# Full citation block printed at the end of each validation report.
REFERENCES = """
REFERENCES — normative values and thresholds used in this validation:

[1] Naatanen R, Paavilainen P, Rinne T, Alho K (2007).
    "The mismatch negativity (MMN) in basic research of central auditory
    processing: A review."
    Clinical Neurophysiology, 118(12):2544-2590.
    doi:10.1016/j.clinph.2007.04.026
    >> Adult MMN amplitude: typically 0.5-5 uV (negative) at frontocentral
       sites; latency 100-250 ms for frequency/duration deviants.
    >> Used for: adult MMN amplitude and latency normal ranges.

[2] Duncan CC, Barry RJ, Connolly JF, Fischer C, Michie PT, Naatanen R,
    Polich J, Reinvang I, Van Petten C (2009).
    "Event-related potentials in clinical research: Guidelines for eliciting,
    recording, and quantifying mismatch negativity, P300, and N400."
    Clinical Neurophysiology, 120(11):1883-1908.
    doi:10.1016/j.clinph.2009.07.045
    >> Minimum 150 artifact-free epochs recommended (100 acceptable).
    >> Amplitude rejection threshold: +/-75 to +/-150 uV typical.
    >> MMN measured at Fz or FCz, referenced to nose or average.
    >> Used for: minimum epoch counts, ERP amplitude limits, rejection rate
       thresholds, frontocentral channel selection.

[3] Cheour M, Leppanen PHT, Kraus N (2000).
    "Mismatch negativity (MMN) as a tool for investigating auditory
    discrimination and sensory memory in infants and children."
    Clinical Neurophysiology, 111(1):4-16.
    doi:10.1016/S1388-2457(99)00191-1
    >> Children show MMN from birth; amplitude can be larger and more
       variable than adults (up to 8-10 uV in some paradigms).
    >> School-age latency: 150-300 ms.
    >> Used for: child MMN amplitude and latency ranges.

[4] Morr ML, Shafer VL, Kreuzer JA, Kurtzberg D (2002).
    "Maturation of mismatch negativity in typically developing infants
    and preschool children."
    Ear and Hearing, 23(2):118-136.
    doi:10.1097/00003446-200204000-00006
    >> MMN latency decreases with age; children 4-8 years: 150-300 ms.
    >> Amplitude variability higher in younger children.
    >> Used for: child MMN latency warning range extension to 350 ms.

[5] Kujala T, Leminen M (2017).
    "Low-level neural auditory discrimination dysfunctions in specific
    language impairment — A review on mismatch negativity findings."
    Developmental Cognitive Neuroscience, 28:65-75.
    doi:10.1016/j.dcn.2017.10.005
    >> Children with SLI/DLD may show reduced or absent MMN.
    >> Relevant context for this clinical population.

[6] Garrido MI, Kilner JM, Stephan KE, Friston KJ (2009).
    "The mismatch negativity: A review of underlying mechanisms."
    Clinical Neurophysiology, 120(3):453-463.
    doi:10.1016/j.clinph.2008.11.029
    >> MMN is maximal at frontocentral sites (Fz, FCz, Cz) and
       inverts polarity at mastoids. Negative polarity at vertex is
       the defining feature.
    >> Used for: polarity check logic and frontocentral channel selection.

[7] Picton TW, Bentin S, Berg P, Donchin E, Hillyard SA, Johnson R Jr,
    Miller GA, Ritter W, Ruchkin DS, Rugg MD, Taylor MJ (2000).
    "Guidelines for using human event-related potentials to study
    cognition: Recording standards and publication criteria."
    Psychophysiology, 37(2):127-152.
    doi:10.1111/1469-8986.3720127
    >> Baseline correction: pre-stimulus interval should yield mean ~ 0 uV.
    >> ERP amplitudes exceeding 20-25 uV suggest residual artifact.
    >> Used for: baseline and ERP amplitude sanity checks.
"""


def validate_results(patient_id, epochs, evokeds, mmns, ica, eog_indices,
                     n_dropped, patient_info, logger):
    """Run validation checks on processed data and log a structured report.

    Uses age-appropriate normative thresholds from published literature.
    Logs PASS/WARNING/FAIL for each check, with a full reference list.
    """
    age_group = patient_info.get('age_group', 'unknown')
    norms = NORMS[age_group]

    logger.info('')
    logger.info('=' * 70)
    logger.info('  VALIDATION REPORT: %s', patient_id)
    logger.info('=' * 70)

    # Log patient info
    logger.info('--- Patient Info ---')
    age = patient_info.get('age')
    sex = patient_info.get('sex')
    diag = patient_info.get('diagnosis')
    logger.info('  Age:       %s', f'{age} years' if age else 'unknown')
    logger.info('  Sex:       %s', sex if sex else 'unknown')
    logger.info('  Diagnosis: %s', diag if diag else 'unknown')
    logger.info('  Norms:     %s', age_group.upper())
    if age_group == 'unknown':
        logger.info('             (using conservative union of child + adult ranges)')

    warnings_count = 0
    fails_count = 0

    def log_check(name, status, detail, refs=''):
        nonlocal warnings_count, fails_count
        ref_str = f'  [{refs}]' if refs else ''
        if status == 'FAIL':
            fails_count += 1
            logger.error('  [FAIL]    %-30s  %s%s', name, detail, ref_str)
        elif status == 'WARNING':
            warnings_count += 1
            logger.warning('  [WARNING] %-30s  %s%s', name, detail, ref_str)
        else:
            logger.info('  [PASS]    %-30s  %s%s', name, detail, ref_str)

    # ── 1. Epoch counts ──────────────────────────────────────────────────
    logger.info('--- Epoch Counts [ref 2] ---')
    total_epochs = len(epochs)
    event_id = epochs.event_id
    min_ep = norms['min_epochs']

    for cond in ('standard', 'deviant_left', 'deviant_right'):
        if cond not in event_id:
            log_check(f'{cond} epochs', 'FAIL',
                      'condition missing from data', 'ref 2')
            continue
        n = len(epochs[cond])
        if n == 0:
            log_check(f'{cond} epochs', 'FAIL',
                      f'{n} epochs (none survived)', 'ref 2')
        elif n < min_ep:
            log_check(f'{cond} epochs', 'WARNING',
                      f'{n} epochs (< {min_ep} recommended minimum)',
                      'ref 2')
        else:
            log_check(f'{cond} epochs', 'PASS', f'{n} epochs', 'ref 2')

    drop_pct = (n_dropped / (total_epochs + n_dropped) * 100
                if (total_epochs + n_dropped) > 0 else 0)
    if drop_pct > norms['reject_fail']:
        log_check('Epoch rejection rate', 'FAIL',
                  f'{n_dropped} dropped ({drop_pct:.1f}% > '
                  f'{norms["reject_fail"]}% limit)', 'ref 2')
    elif drop_pct > norms['reject_warn']:
        log_check('Epoch rejection rate', 'WARNING',
                  f'{n_dropped} dropped ({drop_pct:.1f}%)', 'ref 2')
    else:
        log_check('Epoch rejection rate', 'PASS',
                  f'{n_dropped} dropped ({drop_pct:.1f}%)', 'ref 2')

    # ── 2. ICA quality ───────────────────────────────────────────────────
    logger.info('--- ICA [ref 6] ---')
    n_excluded = len(eog_indices)
    if n_excluded == 0:
        log_check('ICA EOG exclusion', 'WARNING',
                  'no components excluded (eye artifacts may remain)', 'ref 6')
    elif n_excluded > 5:
        log_check('ICA EOG exclusion', 'WARNING',
                  f'{n_excluded} excluded (unusually many — possible '
                  f'over-rejection)', 'ref 6')
    else:
        log_check('ICA EOG exclusion', 'PASS',
                  f'{n_excluded} component(s) excluded: '
                  f'{list(eog_indices)}', 'ref 6')

    # ── 3. Baseline ──────────────────────────────────────────────────────
    logger.info('--- Baseline [ref 7] ---')
    if 'standard' in evokeds:
        std = evokeds['standard']
        bl_mask = std.times <= 0
        bl_data = std.data[:, bl_mask] * 1e6
        bl_mean_abs = np.abs(bl_data.mean())
        bl_mean_val = bl_data.mean()
        if bl_mean_abs > norms['baseline_max']:
            log_check('Baseline correction', 'WARNING',
                      f'mean = {bl_mean_val:.4f} uV '
                      f'(|mean| > {norms["baseline_max"]} uV)', 'ref 7')
        else:
            log_check('Baseline correction', 'PASS',
                      f'mean = {bl_mean_val:.4f} uV', 'ref 7')

    # ── 4. ERP amplitudes ────────────────────────────────────────────────
    erp_max = norms['erp_amp_max']
    logger.info('--- ERP Amplitudes [ref 7] ---')
    for name, evk in evokeds.items():
        amp_range = evk.data * 1e6
        amp_min, amp_max = amp_range.min(), amp_range.max()
        peak = max(abs(amp_min), abs(amp_max))
        if peak > erp_max:
            log_check(f'{name} amplitude', 'WARNING',
                      f'range [{amp_min:.1f}, {amp_max:.1f}] uV '
                      f'(peak {peak:.1f} > {erp_max} uV limit)',
                      'ref 7')
        else:
            log_check(f'{name} amplitude', 'PASS',
                      f'range [{amp_min:.1f}, {amp_max:.1f}] uV', 'ref 7')

    # ── 5. MMN checks ────────────────────────────────────────────────────
    logger.info('--- MMN Difference Waves [ref 1,3,4,6] ---')
    available_fc = [ch for ch in FRONTOCENTRAL_CHS
                    if ch in (mmns.get('mmn_all') or evokeds.get('standard',
                              mne.EvokedArray(np.zeros((1, 1)),
                              mne.create_info(1, 256)))).ch_names]

    amp_normal = norms['mmn_amp_normal']
    amp_warn = norms['mmn_amp_warn']
    lat_normal = norms['mmn_lat_normal']
    lat_warn = norms['mmn_lat_warn']

    for name, mmn in mmns.items():
        if not available_fc:
            log_check(f'{name} polarity', 'FAIL',
                      'no frontocentral channels found', 'ref 6')
            continue

        # Polarity check: MMN should be negative at frontocentral sites
        t_mask = (mmn.times >= 0.1) & (mmn.times <= 0.25)
        if not t_mask.any():
            log_check(f'{name} polarity', 'FAIL',
                      'no data in 100-250ms window', 'ref 6')
            continue

        neg_count = 0
        for ch in available_fc:
            ch_idx = mmn.ch_names.index(ch)
            mean_val = (mmn.data[ch_idx, t_mask] * 1e6).mean()
            if mean_val < 0:
                neg_count += 1

        if neg_count == len(available_fc):
            log_check(f'{name} polarity', 'PASS',
                      f'negative at all {neg_count} frontocentral '
                      f'channels', 'ref 6')
        elif neg_count >= len(available_fc) * 0.5:
            log_check(f'{name} polarity', 'WARNING',
                      f'negative at {neg_count}/{len(available_fc)} '
                      f'frontocentral channels', 'ref 6')
        else:
            log_check(f'{name} polarity', 'FAIL',
                      f'negative at only {neg_count}/{len(available_fc)} '
                      f'frontocentral channels', 'ref 6')

        # Peak amplitude and latency at best frontocentral channel
        best_ch = None
        best_peak = 0
        best_lat = 0
        for ch in available_fc:
            ch_idx = mmn.ch_names.index(ch)
            data_uv = mmn.data[ch_idx, t_mask] * 1e6
            times_ms = mmn.times[t_mask] * 1000
            peak_val = data_uv.min()
            peak_lat = times_ms[np.argmin(data_uv)]
            if peak_val < best_peak:
                best_peak = peak_val
                best_lat = peak_lat
                best_ch = ch

        # Amplitude check
        if amp_normal[0] <= best_peak <= amp_normal[1]:
            log_check(f'{name} amplitude', 'PASS',
                      f'{best_peak:.2f} uV at {best_ch} '
                      f'(normal: {amp_normal[0]} to {amp_normal[1]} uV)',
                      'ref 1,3')
        elif amp_warn[0] <= best_peak <= amp_warn[1]:
            log_check(f'{name} amplitude', 'WARNING',
                      f'{best_peak:.2f} uV at {best_ch} '
                      f'(outside normal {amp_normal[0]} to {amp_normal[1]} uV)',
                      'ref 1,3')
        else:
            log_check(f'{name} amplitude', 'FAIL',
                      f'{best_peak:.2f} uV at {best_ch} '
                      f'(outside range {amp_warn[0]} to {amp_warn[1]} uV)',
                      'ref 1,3')

        # Latency check
        if lat_normal[0] <= best_lat <= lat_normal[1]:
            log_check(f'{name} latency', 'PASS',
                      f'{best_lat:.0f} ms at {best_ch} '
                      f'(normal: {lat_normal[0]}-{lat_normal[1]} ms)',
                      'ref 1,4')
        elif lat_warn[0] <= best_lat <= lat_warn[1]:
            log_check(f'{name} latency', 'WARNING',
                      f'{best_lat:.0f} ms at {best_ch} '
                      f'(outside normal {lat_normal[0]}-{lat_normal[1]} ms)',
                      'ref 1,4')
        else:
            log_check(f'{name} latency', 'FAIL',
                      f'{best_lat:.0f} ms at {best_ch} '
                      f'(expected {lat_warn[0]}-{lat_warn[1]} ms)',
                      'ref 1,4')

    # ── Summary ──────────────────────────────────────────────────────────
    logger.info('--- Summary ---')
    if fails_count == 0 and warnings_count == 0:
        logger.info('  RESULT: ALL CHECKS PASSED')
    elif fails_count == 0:
        logger.warning('  RESULT: PASSED with %d warning(s)', warnings_count)
    else:
        logger.error('  RESULT: %d FAIL(s), %d warning(s)',
                     fails_count, warnings_count)

    # ── References ───────────────────────────────────────────────────────
    for line in REFERENCES.strip().splitlines():
        logger.info('  %s', line)
    logger.info('=' * 70)

    return fails_count, warnings_count


# ── Main Pipeline ────────────────────────────────────────────────────────────

def process_single_file(vhdr_path, output_dir, log_dir, logger):
    """Run the full MMN processing pipeline on a single recording."""
    patient_id = extract_patient_id(vhdr_path)
    visit_info = extract_visit_info(vhdr_path)
    script_dir = Path(__file__).resolve().parent
    patient_info = lookup_patient_info(patient_id, script_dir)
    logger.info(f'Processing {patient_id} / {visit_info}')
    logger.info(f'Input: {vhdr_path}')

    # ── 1. Load raw data ─────────────────────────────────────────────────
    logger.info('Loading raw data...')
    raw = mne.io.read_raw_brainvision(str(vhdr_path), preload=True,
                                       verbose='WARNING')
    logger.info(f'Loaded: {len(raw.ch_names)} channels, '
                f'{raw.info["sfreq"]} Hz, {raw.times[-1]:.1f} s')

    # ── 2. Prepare channels & montage ────────────────────────────────────
    raw = prepare_channels(raw, logger)

    # ── 3. Bandpass filter ───────────────────────────────────────────────
    logger.info(f'Filtering: {FILTER_L_FREQ}–{FILTER_H_FREQ} Hz')
    raw.filter(FILTER_L_FREQ, FILTER_H_FREQ, verbose='WARNING')

    # ── 4. Resample ──────────────────────────────────────────────────────
    orig_sfreq = raw.info['sfreq']
    logger.info(f'Resampling: {orig_sfreq} Hz -> {RESAMPLE_FREQ} Hz')
    raw.resample(RESAMPLE_FREQ, verbose='WARNING')

    # ── 4b. Detect bad channels ─────────────────────────────────────────
    logger.info('Detecting bad channels...')
    bad_channels = detect_bad_channels(raw, logger)

    # ── 5. ICA artifact removal ──────────────────────────────────────────
    logger.info('Fitting ICA...')
    raw_before_ica = raw.copy()

    ica = ICA(n_components=ICA_N_COMPONENTS, method=ICA_METHOD,
              max_iter=ICA_MAX_ITER, random_state=42)
    ica.fit(raw, verbose='WARNING')
    logger.info(f'ICA fitted: {ica.n_components_} components')

    # Auto-detect EOG artifacts
    eog_ch = 'EOG' if 'EOG' in raw.ch_names else None
    if eog_ch is None and 'Fp1' in raw.ch_names:
        eog_ch = 'Fp1'
        logger.info('Using Fp1 as EOG proxy')

    eog_indices = []
    eog_scores = None
    if eog_ch:
        eog_indices, eog_scores = ica.find_bads_eog(raw, ch_name=eog_ch,
                                                      threshold=2.5,
                                                      verbose='WARNING')
        # If default threshold found nothing, retry with a lower threshold
        if not eog_indices:
            logger.info('No EOG components at threshold=2.5, retrying at 2.0')
            eog_indices, eog_scores = ica.find_bads_eog(raw, ch_name=eog_ch,
                                                          threshold=2.0,
                                                          verbose='WARNING')
        ica.exclude = eog_indices
        if eog_indices:
            logger.info(f'EOG components excluded: {eog_indices}')
        else:
            logger.warning('No EOG components found — ICA applied without exclusions')
    else:
        logger.warning('No EOG proxy available — skipping ICA exclusion')

    ica.apply(raw, verbose='WARNING')
    logger.info('ICA applied')

    # ── 5b. Interpolate bad channels ─────────────────────────────────────
    if raw.info['bads']:
        n_bads = len(raw.info['bads'])
        logger.info(f'Interpolating {n_bads} bad channel(s): {raw.info["bads"]}')
        raw.interpolate_bads(reset_bads=True, verbose='WARNING')
        logger.info('Bad channels interpolated')

    # ── 6. Extract events & create epochs ────────────────────────────────
    logger.info('Creating epochs...')
    events, all_event_id = mne.events_from_annotations(raw, verbose='WARNING')
    event_id = build_event_id(all_event_id)
    logger.info(f'Event mapping: {event_id}')

    if not event_id:
        raise ValueError('No stimulus events (s161/s162/s163) found in data')

    epochs = mne.Epochs(raw, events, event_id,
                        tmin=EPOCH_TMIN, tmax=EPOCH_TMAX,
                        baseline=BASELINE, preload=True,
                        reject=EPOCH_REJECT,
                        verbose='WARNING')

    n_dropped = len(epochs.drop_log) - len(epochs)
    if n_dropped:
        logger.info(f'  Dropped {n_dropped} epochs by amplitude rejection '
                     f'(threshold: {EPOCH_REJECT["eeg"] * 1e6:.0f} uV)')

    for cond in event_id:
        n = len(epochs[cond])
        logger.info(f'  {cond}: {n} epochs')
    logger.info(f'  Total: {len(epochs)} epochs')

    # ── 7. Compute ERPs ──────────────────────────────────────────────────
    logger.info('Computing evoked responses...')
    evokeds = {}

    if 'standard' in event_id:
        evokeds['standard'] = epochs['standard'].average()
        evokeds['standard'].comment = 'standard'

    if 'deviant_left' in event_id:
        evokeds['deviant_left'] = epochs['deviant_left'].average()
        evokeds['deviant_left'].comment = 'deviant_left'

    if 'deviant_right' in event_id:
        evokeds['deviant_right'] = epochs['deviant_right'].average()
        evokeds['deviant_right'].comment = 'deviant_right'

    # Combined deviants
    dev_list = [v for k, v in evokeds.items()
                if k in ('deviant_left', 'deviant_right')]
    if len(dev_list) == 2:
        evokeds['deviant_all'] = mne.combine_evoked(dev_list, weights='nave')
        evokeds['deviant_all'].comment = 'deviant_all'
    elif len(dev_list) == 1:
        evokeds['deviant_all'] = dev_list[0].copy()
        evokeds['deviant_all'].comment = 'deviant_all'

    # ── 8. Compute MMN difference waves ──────────────────────────────────
    logger.info('Computing MMN difference waves...')
    mmns = {}

    if 'standard' in evokeds:
        std = evokeds['standard']

        if 'deviant_left' in evokeds:
            mmns['mmn_left'] = mne.combine_evoked(
                [evokeds['deviant_left'], std], weights=[1, -1])
            mmns['mmn_left'].comment = 'mmn_left'

        if 'deviant_right' in evokeds:
            mmns['mmn_right'] = mne.combine_evoked(
                [evokeds['deviant_right'], std], weights=[1, -1])
            mmns['mmn_right'].comment = 'mmn_right'

        if 'deviant_all' in evokeds:
            mmns['mmn_all'] = mne.combine_evoked(
                [evokeds['deviant_all'], std], weights=[1, -1])
            mmns['mmn_all'].comment = 'mmn_all'

    # ── 9. Generate report ───────────────────────────────────────────────
    logger.info('Generating report...')
    report = mne.Report(title=f'MMN report: {patient_id}', verbose='WARNING')

    # Section 1: ICA
    report.add_ica(
        ica=ica,
        title='ICA and automatic artifact components',
        inst=raw_before_ica,
        eog_evoked=None,
        eog_scores=eog_scores,
        tags=('ica', 'qc'),
        n_jobs=1,
    )

    # Section 2: Epochs after rejection
    report.add_epochs(
        epochs=epochs,
        title='Epochs after rejection',
        tags=('epochs', 'qc'),
        psd=True,
    )

    # Sections 3-6: Evoked responses
    for key in ('standard', 'deviant_left', 'deviant_right', 'deviant_all'):
        if key in evokeds:
            report.add_evokeds(
                evokeds=evokeds[key],
                titles=key,
                tags=('evoked', 'mmn'),
                n_time_points=None,
            )

    # Sections 7-9: MMN difference waves
    for key in ('mmn_left', 'mmn_right', 'mmn_all'):
        if key in mmns:
            report.add_evokeds(
                evokeds=mmns[key],
                titles=key,
                tags=('evoked', 'mmn'),
            )

    # Section 10: Per-electrode MMN tables (individual profile)
    for key in ('mmn_left', 'mmn_right', 'mmn_all'):
        if key not in mmns:
            continue
        metrics = measure_mmn_per_electrode(mmns[key])
        if metrics:
            # Full electrode table with target highlighting
            fig = plot_electrode_table(
                metrics, f'{key} — per-electrode metrics',
                target_chs=TARGET_ELECTRODES)
            report.add_figure(fig, title=f'{key} — electrode table',
                              tags=('mmn', 'electrodes'))
            plt.close(fig)

            # Tech Work laterality table (F3,C3 | Fz,FCz,Cz | F4,C4)
            fig = plot_mmn_laterality_table(metrics, key)
            report.add_figure(fig, title=f'{key} — laterality table',
                              tags=('mmn', 'laterality'))
            plt.close(fig)

            logger.info(f'  Added electrode tables for {key} '
                        f'({len(metrics)} channels)')

    # ── 10b. QC checks (Tech Work §6) ─────────────────────────────────
    logger.info('Running QC checks...')
    qc_result = run_qc_checks(raw, epochs, n_dropped, patient_id, logger,
                              bad_channels=bad_channels)

    # Save report
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_filename = f'{patient_id}_{visit_info}_individual_report.html'
    output_path = output_dir / output_filename
    report.save(str(output_path), overwrite=True, open_browser=False,
                verbose='WARNING')
    logger.info(f'Report saved: {output_path}')

    # Save evoked + MMN as .fif for group analysis
    all_evokeds = list(evokeds.values()) + list(mmns.values())
    fif_filename = f'{patient_id}_{visit_info}-ave.fif'
    fif_path = output_dir / fif_filename
    mne.write_evokeds(str(fif_path), all_evokeds, overwrite=True,
                      verbose='WARNING')
    logger.info(f'Evokeds saved: {fif_path}')

    # Save QC result as JSON
    qc_filename = f'{patient_id}_{visit_info}_qc.json'
    qc_path = output_dir / qc_filename
    with open(str(qc_path), 'w', encoding='utf-8') as f:
        json.dump(qc_result, f, indent=2, ensure_ascii=False)
    logger.info(f'QC saved: {qc_path} ({"PASS" if qc_result["qc_pass"] else "FAIL"})')

    # ── 12. Validate results ────────────────────────────────────────────
    validate_results(patient_id, epochs, evokeds, mmns, ica, eog_indices,
                     n_dropped, patient_info, logger)

    return output_path

# ── CLI ──────────────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(
        description='MMN EEG Processing Pipeline')
    parser.add_argument('--input', required=True,
                        help='Path to patient folder or .vhdr file')
    parser.add_argument('--output', required=True,
                        help='Output directory for reports')
    parser.add_argument('--verbose', action='store_true',
                        help='Enable verbose MNE output')
    return parser.parse_args()


def main():
    args = parse_args()

    if not args.verbose:
        mne.set_log_level('WARNING')

    input_path = Path(args.input)
    output_dir = Path(args.output)

    # Discover files
    vhdr_files = discover_vhdr_files(input_path)
    print(f'Found {len(vhdr_files)} .vhdr file(s)')

    # Resolve log directory relative to script location
    script_dir = Path(__file__).resolve().parent
    log_dir = script_dir / 'logs'

    successes = []
    failures = []

    for vhdr_path in vhdr_files:
        patient_id = extract_patient_id(vhdr_path)
        logger = setup_logging(log_dir, patient_id)

        try:
            report_path = process_single_file(vhdr_path, output_dir,
                                              log_dir, logger)
            successes.append((patient_id, report_path))
        except Exception:
            logger.exception(f'Failed to process {vhdr_path}')
            failures.append((patient_id, vhdr_path))

    # Summary
    print(f'\nDone: {len(successes)} succeeded, {len(failures)} failed')
    for pid, path in successes:
        print(f'  OK  {pid}: {path}')
    for pid, path in failures:
        print(f'  FAIL {pid}: {path}')


if __name__ == '__main__':
    main()

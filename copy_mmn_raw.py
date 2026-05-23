"""Copy MMN raw EEG data from network drive to local inputs/ directory.

Reads the mapping file (z_drive_mmns_raw_mapping.txt) to know exactly which
files exist for each patient, then copies them to the local inputs/ folder
preserving the expected directory structure.

The Z: drive (or --server path on Linux) is accessed READ-ONLY.

Usage:
    python copy_mmn_raw.py --dry-run                     # preview only
    python copy_mmn_raw.py                               # copy all mapped patients
    python copy_mmn_raw.py --patients INP0019 INP0036    # copy specific patients
    python copy_mmn_raw.py --server /mnt/z/Academic_perfomance/Data/EEG_behav_data
"""

import argparse
import io
import re
import shutil
import sys
from pathlib import Path

if sys.platform == 'win32':
    if sys.stdout and hasattr(sys.stdout, 'buffer'):
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8',
                                      errors='replace')
    if sys.stderr and hasattr(sys.stderr, 'buffer'):
        sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8',
                                      errors='replace')

# ── Constants ────────────────────────────────────────────────────────────────

SCRIPT_DIR = Path(__file__).resolve().parent
MAPPING_FILE = SCRIPT_DIR / 'z_drive_mmns_raw_mapping.txt'
DEFAULT_BASE = Path('Z:/Academic_perfomance/Data/EEG_behav_data')
DEFAULT_OUTPUT = SCRIPT_DIR / 'inputs'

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
ALL_PATIENTS = HEALTHY | SPEECH_DISORDER


# ── Mapping Parser ───────────────────────────────────────────────────────────

def parse_mapping(mapping_path):
    """Parse z_drive_mmns_raw_mapping.txt into structured entries.

    Returns list of dicts:
      {'patient': 'INP0019', 'visit': 'посещение 5', 'subpath': 'MMNs/Raw',
       'files': ['file1.eeg', 'file1.vhdr', 'file1.vmrk']}
    """
    entries = []
    current = None

    with open(mapping_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.rstrip('\n')
            # Entry header: [INP0019] посещение 5/MMNs/Raw/
            m = re.match(r'^\[(\S+)\]\s+(.+)$', line)
            if m:
                if current and current['files']:
                    entries.append(current)
                patient = m.group(1)
                rel_path = m.group(2).strip()

                # Skip empty or subfolder-only entries
                if '(EMPTY)' in rel_path or '(subfolders only' in rel_path:
                    current = None
                    continue

                # Detect "no Raw subfolder" annotation
                no_raw = '(no Raw subfolder)' in rel_path
                # Clean annotations from path
                rel_path = re.sub(r'\s*\(.*?\)', '', rel_path).rstrip('/')

                # Extract visit folder (everything before /MMNs)
                parts = rel_path.split('/MMNs')
                visit = parts[0] if parts else rel_path
                if len(parts) > 1:
                    subpath = 'MMNs' + parts[1]
                else:
                    subpath = 'MMNs'
                subpath = subpath.rstrip('/')

                # If no Raw subfolder in source, note it but still store
                # to local as MMNs/Raw for consistency
                current = {
                    'patient': patient,
                    'visit': visit,
                    'subpath': subpath,
                    'no_raw': no_raw,
                    'files': [],
                }
                continue
            # File line:   filename.ext
            if current and line.startswith('  ') and line.strip():
                fname = line.strip()
                # Skip annotations and non-EEG files
                if not fname.startswith('('):
                    current['files'].append(fname)

    if current and current['files']:
        entries.append(current)

    return entries


def extract_base_patient_id(patient_str):
    """Extract base INP#### ID from strings like 'INP0089_RNS004'."""
    m = re.match(r'(INP\d+)', patient_str)
    return m.group(1) if m else patient_str


# ── Copy Logic ───────────────────────────────────────────────────────────────

def copy_patient_files(entries, base_path, output_dir, target_patients,
                       dry_run=False):
    """Copy raw files for target patients from network drive to local dir."""
    copied = 0
    skipped = 0
    errors = 0
    not_found = set()

    # Build lookup: base_patient_id -> list of entries
    patient_entries = {}
    for entry in entries:
        base_id = extract_base_patient_id(entry['patient'])
        patient_entries.setdefault(base_id, []).append(entry)

    for patient_id in sorted(target_patients):
        if patient_id not in patient_entries:
            print(f'  MISS {patient_id}: not in mapping file')
            not_found.add(patient_id)
            continue

        p_entries = patient_entries[patient_id]
        # Use the first entry that has files
        entry = p_entries[0]

        # Source: base_path / patient_folder / visit / MMNs/Raw/ (or MMNs/)
        src_dir = base_path / entry['patient'] / entry['visit'] / entry['subpath']
        # Destination: always normalize to MMNs/Raw/ locally
        dst_dir = output_dir / patient_id / entry['visit'] / 'MMNs' / 'Raw'

        for fname in entry['files']:
            # Only copy EEG triplet files
            if not any(fname.endswith(ext) for ext in ('.eeg', '.vhdr', '.vmrk')):
                continue
            src_file = src_dir / fname
            dst_file = dst_dir / fname

            if dst_file.exists():
                print(f'  SKIP {patient_id}/{fname}: already exists')
                skipped += 1
                continue

            if dry_run:
                print(f'  COPY {patient_id}/{fname}')
                print(f'       {src_file} -> {dst_file}')
                copied += 1
                continue

            try:
                dst_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(str(src_file), str(dst_file))
                print(f'  OK   {patient_id}/{fname}')
                copied += 1
            except Exception as e:
                print(f'  FAIL {patient_id}/{fname}: {e}')
                errors += 1

    return copied, skipped, errors, not_found


# ── CLI ──────────────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(
        description='Copy MMN raw EEG data from network drive to local inputs/')
    parser.add_argument('--server', type=str, default=None,
                        help='Override base path (e.g., /mnt/z/Academic_perfomance'
                             '/Data/EEG_behav_data for Linux)')
    parser.add_argument('--output', type=str, default=None,
                        help='Output directory (default: inputs/)')
    parser.add_argument('--patients', nargs='+', default=None,
                        help='Specific patient IDs to copy (default: all)')
    parser.add_argument('--dry-run', action='store_true',
                        help='Preview copies without writing')
    parser.add_argument('--mapping', type=str, default=None,
                        help='Path to mapping file (default: z_drive_mmns_raw'
                             '_mapping.txt)')
    return parser.parse_args()


def main():
    args = parse_args()

    mapping_path = Path(args.mapping) if args.mapping else MAPPING_FILE
    if not mapping_path.exists():
        print(f'ERROR: Mapping file not found: {mapping_path}')
        print('Run the Z: drive scan first to create this file.')
        sys.exit(1)

    base_path = Path(args.server) if args.server else DEFAULT_BASE
    output_dir = Path(args.output) if args.output else DEFAULT_OUTPUT

    if args.patients:
        target = set(args.patients)
    else:
        target = ALL_PATIENTS

    print(f'Mapping file: {mapping_path}')
    print(f'Source:        {base_path}')
    print(f'Destination:   {output_dir}')
    print(f'Patients:      {len(target)}')
    if args.dry_run:
        print('MODE:          DRY RUN (no files will be copied)')
    print()

    entries = parse_mapping(mapping_path)
    print(f'Parsed {len(entries)} entries from mapping file')
    print()

    copied, skipped, errors, not_found = copy_patient_files(
        entries, base_path, output_dir, target, dry_run=args.dry_run)

    print(f'\nDone: {copied} copied, {skipped} skipped, {errors} errors')
    if not_found:
        print(f'Missing from mapping: {sorted(not_found)}')


if __name__ == '__main__':
    main()

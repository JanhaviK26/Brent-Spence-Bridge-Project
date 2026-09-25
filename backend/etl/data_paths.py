"""Analysis CSV discovery: B27 (MUX) and legacy Strain/TT files."""

import os
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from etl.column_mapping import normalize_logger_dataframe

# Registered datasets (add more entries here as needed).
ANALYSIS_DATASETS: List[Dict[str, Any]] = [
    {
        'id': 'b27',
        'label': 'B27 — training folder (MUX → Strain/TT)',
        'relative_path': ('training', 'B27.csv'),
        'format': 'mux',
    },
    {
        'id': 'dataaaa1',
        'label': 'dataaaa1 — train 2 folder (Strain/TT)',
        'relative_path': ('train 2', 'dataaaa1.csv'),
        'format': 'legacy',
    },
    {
        'id': 'm16',
        'label': 'M16 — endpier1 (MUX → Strain/TT)',
        'relative_path': ('endpier1', 'M16.csv'),
        'format': 'mux',
    },
]


def _data_root(base_dir: str) -> str:
    return os.path.abspath(os.path.join(base_dir, '..', 'data'))


def _dataset_path(base_dir: str, dataset: Dict[str, Any], env_data_dir: Optional[str] = None) -> str:
    if env_data_dir:
        candidate = os.path.join(env_data_dir, *dataset['relative_path'])
        if os.path.exists(candidate):
            return os.path.abspath(candidate)
    return os.path.abspath(os.path.join(_data_root(base_dir), *dataset['relative_path']))


def list_analysis_datasets(base_dir: str, env_data_dir: Optional[str] = None) -> List[Dict[str, Any]]:
    """Return metadata for each registered file that exists on disk."""
    env_data_dir = env_data_dir or os.environ.get('DATA_DIR')
    found: List[Dict[str, Any]] = []
    for dataset in ANALYSIS_DATASETS:
        path = _dataset_path(base_dir, dataset, env_data_dir)
        if os.path.exists(path):
            found.append({
                **dataset,
                'path': path,
                'filename': os.path.basename(path),
            })
    return found


def resolve_analysis_csv(
    base_dir: str,
    source_id: Optional[str] = None,
    env_data_dir: Optional[str] = None,
) -> Tuple[Optional[str], Optional[Dict[str, Any]]]:
    """
    Resolve CSV path and dataset metadata.
    source_id: 'b27' | 'dataaaa1' | 'm16' | None (first available).
    """
    datasets = list_analysis_datasets(base_dir, env_data_dir)
    if not datasets:
        return None, None
    if source_id:
        for ds in datasets:
            if ds['id'] == source_id:
                return ds['path'], ds
        return None, None
    return datasets[0]['path'], datasets[0]


def load_analysis_dataframe(
    base_dir: str,
    source_id: Optional[str] = None,
) -> Tuple[Optional[pd.DataFrame], Optional[str], Optional[Dict[str, Any]], Optional[str]]:
    """
    Load and normalize an analysis CSV.
    Returns (dataframe, absolute_path, dataset_meta, error_message).
    """
    csv_path, meta = resolve_analysis_csv(base_dir, source_id)
    if not csv_path:
        if source_id:
            return None, None, None, f'Data file not found for source "{source_id}".'
        return None, None, None, 'No analysis CSV files found under data/training, train 2, or endpier1.'

    df = pd.read_csv(csv_path)
    df.columns = [str(c).strip().lstrip('\ufeff') for c in df.columns]
    df = normalize_logger_dataframe(df)
    return df, csv_path, meta, None


def resolve_record_column(columns) -> Optional[str]:
    import re

    col_list = list(columns)
    if 'Record no' in col_list:
        return 'Record no'
    for candidate in ['Record No', 'record no', 'record_no', 'RECORD', 'RECORD NO', 'Record']:
        if candidate in col_list:
            return candidate
    for col in col_list:
        normalized = re.sub(r'\s+', ' ', str(col).strip().lstrip('\ufeff')).upper()
        if normalized in ('RECORD', 'RECORD NO', 'RECORDNO'):
            return col
    for col in col_list:
        cl = str(col).strip().lstrip('\ufeff').lower()
        if cl == 'record' or ('record' in cl and 'no' in cl):
            return col
    return None

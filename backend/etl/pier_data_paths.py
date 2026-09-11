"""CSV paths for monitor pier plot data (relative to project data/ root)."""

import os
from typing import Dict, Optional

PIER_DATA_FILES: Dict[int, str] = {
    1: os.path.join('endpier1', 'M16.csv'),
    2: os.path.join('pier2', 'CR1000XESeries_TableL1 (1).csv'),
    4: os.path.join('endpier4', 'B27.csv'),
}

# Strain gauge slots returned by /plot-data for each pier.
PIER_STRAIN_SLOT_COUNT: Dict[int, int] = {
    1: 17,
    2: 17,
    4: 30,
}


def resolve_pier_csv_path(pier_num: int, data_dir: Optional[str] = None) -> Optional[str]:
    """Absolute path to pier CSV if configured and present."""
    rel = PIER_DATA_FILES.get(int(pier_num))
    if not rel:
        return None
    if data_dir:
        root = data_dir
    else:
        root = os.environ.get('DATA_DIR') or os.path.abspath(
            os.path.join(os.path.dirname(__file__), '..', '..', 'data'),
        )
    path = os.path.join(root, rel)
    return path if os.path.exists(path) else None


def pier_strain_slot_count(pier_num: int) -> int:
    return PIER_STRAIN_SLOT_COUNT.get(int(pier_num), 17)

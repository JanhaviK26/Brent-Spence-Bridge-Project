#!/usr/bin/env python3
"""Transform a raw MUX logger CSV to canonical Strain(n) / TT(n) column names."""

import argparse
import os
import sys

import pandas as pd

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from etl.column_mapping import apply_mux_column_mapping, has_mux_columns, MUX_COLUMN_MAPPING_DOC


def main():
    parser = argparse.ArgumentParser(
        description='Rename MUX1D/MUX2D columns to Strain(n) and TT(n).',
        epilog=MUX_COLUMN_MAPPING_DOC,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument('input_csv', help='Raw logger CSV path')
    parser.add_argument('-o', '--output', help='Output CSV path (default: input with _canonical suffix)')
    args = parser.parse_args()

    if not os.path.exists(args.input_csv):
        print(f'File not found: {args.input_csv}', file=sys.stderr)
        sys.exit(1)

    df = pd.read_csv(args.input_csv)
    df.columns = [str(c).strip() for c in df.columns]

    if not has_mux_columns(df.columns):
        print('No MUX1D/MUX2D columns found; file unchanged.', file=sys.stderr)
        sys.exit(1)

    out_df = apply_mux_column_mapping(df)
    base, ext = os.path.splitext(args.input_csv)
    output = args.output or f'{base}_canonical{ext or ".csv"}'
    out_df.to_csv(output, index=False)
    print(f'Wrote {output} ({len(out_df)} rows, {len(out_df.columns)} columns)')


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Create reviewer-facing tables with final_o4_orth reused as the reference row."""
from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('--aggregated-dir', type=Path, required=True)
    ns = parser.parse_args()
    agg = ns.aggregated_dir
    for name in ('mean_std_numeric.csv', 'mean_std_pretty.csv', 'manuscript_compact.csv'):
        path = agg / name
        if not path.is_file():
            continue
        df = pd.read_csv(path)
        if 'variant' not in df.columns:
            continue
        final = df[df['variant'] == 'final_o4_orth'].copy()
        if final.empty:
            continue
        alias = final.copy()
        alias['variant'] = 'final_o4_orth_reference'
        out = pd.concat([df, alias], ignore_index=True)
        sort_cols = [c for c in ('target','dataset','backbone','variant') if c in out.columns]
        if sort_cols:
            out = out.sort_values(sort_cols, kind='stable')
        out.to_csv(agg / name.replace('.csv', '_with_reference_alias.csv'), index=False)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

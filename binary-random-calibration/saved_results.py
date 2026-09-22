"""Portable paths and readers for the published run and fresh simulation outputs."""
from pathlib import Path
import argparse
import pandas as pd

HERE=Path(__file__).resolve().parent
DEFAULT_RUN=HERE/'results/full_20260922T011446_433534Z'


def selected_run():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,default=DEFAULT_RUN,
                        help='Directory containing run_config.json and saved CSV or CSV.gz files')
    return parser.parse_args().output.resolve()


def read_csv(run,name,**kwargs):
    path=Path(run)/name
    if not path.exists(): path=path.with_suffix(path.suffix+'.gz')
    return pd.read_csv(path,**kwargs)

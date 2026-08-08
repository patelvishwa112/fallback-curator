"""The zero-setup default: a local CSV/Parquet/JSONL file. This is what
the bundled sample dataset uses, so `pip install fallback-curator` +
the quickstart works before you've connected any real data source."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from fallback_curator.config import LocalFileSourceCfg
from fallback_curator.data.base import apply_column_map, clean_utterances


class LocalFileDataSource:
    def __init__(self, cfg: LocalFileSourceCfg):
        self.cfg = cfg

    def load_utterances(self) -> pd.DataFrame:
        path = Path(self.cfg.path)
        if not path.exists():
            raise FileNotFoundError(
                f"data_source.local_file.path={str(path)!r} does not exist. "
                "Point it at your own CSV/Parquet/JSONL export, or leave the default to use "
                "the bundled sample dataset."
            )
        fmt = self.cfg.format
        if fmt == "auto":
            fmt = {"csv": "csv", "parquet": "parquet", "jsonl": "jsonl", "json": "jsonl"}.get(
                path.suffix.lstrip(".").lower()
            )
            if fmt is None:
                raise ValueError(
                    f"Can't infer format from extension {path.suffix!r}; set "
                    "data_source.local_file.format explicitly to csv|parquet|jsonl."
                )

        if fmt == "csv":
            df = pd.read_csv(path)
        elif fmt == "parquet":
            df = pd.read_parquet(path)
        elif fmt == "jsonl":
            df = pd.read_json(path, lines=True)
        else:
            raise ValueError(f"Unknown format {fmt!r}")

        df = apply_column_map(df, self.cfg.column_map)
        return clean_utterances(df)

"""SQLite によるローカルデータストア。"""
from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path

import pandas as pd

DATE_COLS = {"prices": ["Date"], "fin_summary": ["DiscDate"], "disclosures": ["DiscDate"],
             "margin": ["PubDate", "Date"], "scr_prices": ["Date"], "scr_fin": ["DiscDate"], "short_ratio": ["Date"], "short_pos": ["DiscDate", "CalcDate"],
             "scores": ["Date"], "predictions": ["Date"]}
KEYS = {"prices": ["Date", "Code"], "fin_summary": ["DiscDate", "DiscTime", "Code", "DocType"],
        "listed": ["Code"], "disclosures": ["DiscDate", "DiscTime", "Code", "Title"],
        "margin": ["Date", "Code"], "short_ratio": ["Date", "S33"],
        "short_pos": ["DiscDate", "CalcDate", "Code", "SSName", "FundName"],
        "scr_prices": ["Date", "Code"], "scr_fin": ["DiscDate", "DiscTime", "Code", "DocType"],
        "scr_listed": ["Code"]}
STR_COLS = ["Code", "S33"]


class Store:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    @contextmanager
    def conn(self):
        con = sqlite3.connect(self.path)
        try:
            yield con
            con.commit()
        finally:
            con.close()

    def has(self, table: str) -> bool:
        with self.conn() as con:
            r = con.execute("SELECT name FROM sqlite_master WHERE type='table' AND name=?", (table,))
            return r.fetchone() is not None

    def upsert(self, table: str, df: pd.DataFrame) -> int:
        """既存データとマージし、キー重複は新しい方で置き換える。"""
        if df.empty:
            return 0
        if self.has(table) and table in KEYS:
            old = self.read(table)
            df = pd.concat([old, df], ignore_index=True)
            df = df.drop_duplicates(subset=KEYS[table], keep="last")
        self.write(table, df)
        return len(df)

    def drop(self, table: str) -> None:
        with self.conn() as con:
            con.execute(f'DROP TABLE IF EXISTS "{table}"')

    def tables(self) -> list[str]:
        with self.conn() as con:
            return [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")]

    def write(self, table: str, df: pd.DataFrame) -> None:
        df = df.copy()
        for c in df.columns:
            if pd.api.types.is_datetime64_any_dtype(df[c]):
                df[c] = df[c].dt.strftime("%Y-%m-%d")
        with self.conn() as con:
            df.to_sql(table, con, if_exists="replace", index=False)

    def read(self, table: str) -> pd.DataFrame:
        if not self.has(table):
            return pd.DataFrame()
        with self.conn() as con:
            df = pd.read_sql_query(f'SELECT * FROM "{table}"', con)
        for c in DATE_COLS.get(table, []):
            if c in df.columns:
                df[c] = pd.to_datetime(df[c])
        for c in STR_COLS:
            if c in df.columns:
                df[c] = df[c].astype(str)
        return df

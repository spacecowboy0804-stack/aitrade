"""ペーパートレード（仮想売買）エンジン。

実際の発注は一切行わない。売買ルール:
  - rebalance: 引け後に最新スコアで目標ポートフォリオを決め、成行注文を「予約」
  - update:    予約注文をシグナル日の翌営業日の寄付（未調整の始値 O）で約定させる
  - 株数は単元株（既定 100 株）単位に切り捨て、手数料等は cost_bps で近似
  - 株式分割は AdjFactor（分割日に 1 以外）を使って保有株数を補正
  - 配当は考慮しない（既知の制約）
"""
from __future__ import annotations

import json
import math

import pandas as pd

from .store import Store

POS_COLS = ["Code", "Shares", "AvgCost"]
ORDER_COLS = ["OrderId", "SignalDate", "Code", "Side", "Shares", "Status", "FillDate", "FillPrice", "Note"]


class PaperBroker:
    def __init__(self, store: Store, initial_cash: float, lot_size: int = 100, cost_bps: float = 10) -> None:
        self.store, self.lot, self.cost = store, lot_size, cost_bps / 1e4
        meta = self._meta()
        if not meta:
            meta = {"cash": float(initial_cash), "initial_cash": float(initial_cash), "last_date": None}
            self._save_meta(meta)
        self.meta = meta

    # --- 永続化 ---------------------------------------------------------
    def _meta(self) -> dict:
        df = self.store.read("paper_meta")
        return json.loads(df["json"].iloc[0]) if not df.empty else {}

    def _save_meta(self, meta: dict) -> None:
        self.store.write("paper_meta", pd.DataFrame({"json": [json.dumps(meta)]}))

    def positions(self) -> pd.DataFrame:
        df = self.store.read("paper_positions")
        return df if not df.empty else pd.DataFrame(columns=POS_COLS)

    def orders(self) -> pd.DataFrame:
        df = self.store.read("paper_orders")
        return df if not df.empty else pd.DataFrame(columns=ORDER_COLS)

    def equity_history(self) -> pd.DataFrame:
        df = self.store.read("paper_equity")
        if not df.empty:
            df["Date"] = pd.to_datetime(df["Date"])
        return df

    # --- 評価 -----------------------------------------------------------
    @staticmethod
    def _close_on(prices: pd.DataFrame, date) -> pd.Series:
        d = prices[prices["Date"] == pd.Timestamp(date)]
        return d.set_index("Code")["C"]

    def equity(self, prices: pd.DataFrame, date) -> float:
        pos = self.positions()
        close = self._close_on(prices, date)
        mv = sum(float(r.Shares) * float(close.get(r.Code, float("nan"))) for r in pos.itertuples())
        return self.meta["cash"] + (mv if not math.isnan(mv) else 0.0)

    # --- 注文生成 -------------------------------------------------------
    def rebalance(self, scores: pd.DataFrame, prices: pd.DataFrame, top_n: int) -> pd.DataFrame:
        """最新スコア上位 top_n 銘柄を等金額で保有するよう注文を予約する。"""
        if (self.orders()["Status"] == "pending").any():
            raise RuntimeError("未約定の注文があります。先に `paper update` を実行してください")
        sig_date = scores["Date"].max()
        close = self._close_on(prices, sig_date)
        targets = scores.sort_values("final_score", ascending=False).head(top_n)["Code"].tolist()
        eq = self.equity(prices, sig_date)
        per = eq / max(len(targets), 1) * (1 - self.cost)  # コスト分を残す
        pos = self.positions().set_index("Code")["Shares"] if not self.positions().empty else pd.Series(dtype=float)
        new = []
        codes = set(targets) | set(pos.index)
        for code in sorted(codes):
            cur = int(pos.get(code, 0))
            tgt = 0
            if code in targets and code in close.index and close[code] > 0:
                tgt = int(per // (close[code] * self.lot)) * self.lot
            diff = tgt - cur
            if diff != 0:
                new.append({"SignalDate": pd.Timestamp(sig_date).strftime("%Y-%m-%d"), "Code": code,
                            "Side": "BUY" if diff > 0 else "SELL", "Shares": abs(diff),
                            "Status": "pending", "FillDate": None, "FillPrice": None, "Note": ""})
        orders = self.orders()
        start = int(orders["OrderId"].max()) + 1 if not orders.empty else 1
        new_df = pd.DataFrame(new, columns=ORDER_COLS[1:])
        new_df.insert(0, "OrderId", range(start, start + len(new_df)))
        self.store.write("paper_orders", pd.concat([orders, new_df], ignore_index=True) if not orders.empty else new_df)
        return new_df

    # --- 約定・評価更新 -------------------------------------------------
    def update(self, prices: pd.DataFrame) -> dict:
        orders = self.orders()
        pos = self.positions().set_index("Code") if not self.positions().empty else pd.DataFrame(columns=POS_COLS[1:])
        dates = sorted(prices["Date"].unique())
        last = pd.Timestamp(self.meta["last_date"]) if self.meta.get("last_date") else None
        filled = 0
        for d in dates:
            d = pd.Timestamp(d)
            if last is not None and d <= last:
                continue
            day = prices[prices["Date"] == d].set_index("Code")
            # 1) 株式分割の反映
            for code in list(pos.index):
                f = day["AdjFactor"].get(code) if code in day.index else None
                if f and f > 0 and abs(f - 1) > 1e-9:
                    pos.loc[code, "Shares"] = round(pos.loc[code, "Shares"] / f)
                    pos.loc[code, "AvgCost"] = pos.loc[code, "AvgCost"] * f
            # 2) シグナル日 < d の予約注文を d の寄付で約定（売り→買いの順）
            pend = orders[(orders["Status"] == "pending") & (pd.to_datetime(orders["SignalDate"]) < d)]
            for idx in list(pend[pend["Side"] == "SELL"].index) + list(pend[pend["Side"] == "BUY"].index):
                o = orders.loc[idx]
                if o["Code"] not in day.index or pd.isna(day.loc[o["Code"], "O"]):
                    orders.loc[idx, "Note"] = f"{d.date()} 価格なし・繰越"
                    continue
                px = float(day.loc[o["Code"], "O"])
                sh = int(o["Shares"])
                if o["Side"] == "SELL":
                    sh = min(sh, int(pos.loc[o["Code"], "Shares"]) if o["Code"] in pos.index else 0)
                    self.meta["cash"] += sh * px * (1 - self.cost)
                    pos.loc[o["Code"], "Shares"] = pos.loc[o["Code"], "Shares"] - sh
                else:
                    affordable = int(self.meta["cash"] // (px * (1 + self.cost) * self.lot)) * self.lot
                    if affordable < sh:
                        orders.loc[idx, "Note"] = f"資金不足のため {sh}→{affordable} 株"
                        sh = affordable
                    if sh > 0:
                        cur = pos.loc[o["Code"], "Shares"] if o["Code"] in pos.index else 0
                        cost0 = pos.loc[o["Code"], "AvgCost"] if o["Code"] in pos.index else 0
                        pos.loc[o["Code"], "AvgCost"] = (cur * cost0 + sh * px) / (cur + sh)
                        pos.loc[o["Code"], "Shares"] = cur + sh
                        self.meta["cash"] -= sh * px * (1 + self.cost)
                orders.loc[idx, ["Status", "FillDate", "FillPrice", "Shares"]] = ["filled", d.strftime("%Y-%m-%d"), px, sh]
                filled += 1
            pos = pos[pos["Shares"] > 0]
            # 3) 終値で評価額を記録
            mv = sum(float(r.Shares) * float(day.loc[c, "C"]) for c, r in pos.iterrows() if c in day.index)
            self._append_equity(d, self.meta["cash"], mv)
            self.meta["last_date"] = d.strftime("%Y-%m-%d")
        self.store.write("paper_orders", orders)
        self.store.write("paper_positions", pos.reset_index().rename(columns={"index": "Code"})[POS_COLS])
        self._save_meta(self.meta)
        return {"filled": filled, "cash": self.meta["cash"], "last_date": self.meta["last_date"]}

    def _append_equity(self, d: pd.Timestamp, cash: float, mv: float) -> None:
        hist = self.store.read("paper_equity")
        row = pd.DataFrame({"Date": [d.strftime("%Y-%m-%d")], "Cash": [cash],
                            "MarketValue": [mv], "Equity": [cash + mv]})
        self.store.write("paper_equity", pd.concat([hist, row], ignore_index=True) if not hist.empty else row)

    def start_from(self, date) -> None:
        """ペーパートレード開始日を設定（それ以前の価格履歴は評価しない）。"""
        if self.meta.get("last_date") is None:
            self.meta["last_date"] = pd.Timestamp(date).strftime("%Y-%m-%d")
            self._save_meta(self.meta)

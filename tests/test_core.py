import numpy as np
import pandas as pd
import pytest

from jpstock import backtest, model
from jpstock.data.sample import SampleProvider
from jpstock.features import FEATURES, add_target, build_dataset, fundamental
from jpstock.paper import PaperBroker
from jpstock.store import Store


@pytest.fixture(scope="module")
def sample():
    prov = SampleProvider(n_stocks=12, n_days=400)
    codes = prov.universe("")
    return prov, prov.prices(codes, "2000-01-01", "2100-01-01"), prov.fin_summary(codes)


def test_target_is_next_open_to_open(sample):
    _, prices, _ = sample
    df = add_target(prices, horizon=5)
    one = df[df["Code"] == "SYN01"].reset_index(drop=True)
    t = 10
    expected = one.loc[t + 6, "AdjO"] / one.loc[t + 1, "AdjO"] - 1
    assert one.loc[t, "fwd_ret"] == pytest.approx(expected)
    assert one["fwd_ret"].tail(6).isna().all()  # 未来が無い末尾は NaN


def test_fundamentals_available_only_after_disclosure_day():
    dates = pd.bdate_range("2024-01-01", periods=6)
    df = pd.DataFrame({"Date": dates, "Code": "A", "C": 100.0})
    fin = pd.DataFrame({"DiscDate": [dates[2]], "DiscTime": ["15:00"], "Code": ["A"],
                        "NP": [10.0], "Eq": [100.0], "OP": [5.0], "Sales": [50.0],
                        "FEPS": [np.nan], "EPS": [2.0], "BPS": [50.0], "FNP": [np.nan]})
    out = fundamental(df, fin).sort_values("Date").reset_index(drop=True)
    assert out.loc[:2, "roe"].isna().all()      # 開示当日までは使えない
    assert out.loc[3, "roe"] == pytest.approx(0.1)  # 翌営業日から利用


def test_features_are_cross_sectional_ranks(sample):
    _, prices, fin = sample
    ds = build_dataset(prices, fin, 5)
    vals = ds[FEATURES].stack().dropna()
    assert len(vals) > 0
    assert vals.between(0, 1).all()


def test_walk_forward_has_no_train_test_overlap(sample, monkeypatch):
    _, prices, fin = sample
    ds = build_dataset(prices, fin, 5)
    seen = []
    orig = model.fit

    def spy(train, *args):
        seen.append(train["Date"].max())
        return orig(train, *args)

    monkeypatch.setattr(model, "fit", spy)
    wf = model.walk_forward(ds, horizon=5, train_window=200, retrain_every=20, min_train_dates=60)
    dates = np.sort(ds["Date"].unique())
    first_pred = wf.predictions["Date"].min()
    gap = list(dates).index(first_pred) - list(dates).index(seen[0])
    assert gap > 5  # 学習最終日と予測開始日の間に horizon 以上の空き（パージ）


def test_backtest_oracle_beats_random(sample):
    _, prices, fin = sample
    ds = build_dataset(prices, fin, 5).dropna(subset=["fwd_ret"])
    preds = ds[["Date", "Code", "fwd_ret"]].copy()
    preds["pred"] = preds["fwd_ret"]
    _, oracle = backtest.run(preds, prices, 3, 5, 10)
    preds["pred"] = np.random.default_rng(0).random(len(preds))
    _, rnd = backtest.run(preds, prices, 3, 5, 10)
    assert oracle["strategy"]["cagr"] > rnd["strategy"]["cagr"]


def _prices(rows):
    return pd.DataFrame(rows, columns=["Date", "Code", "O", "C", "AdjFactor"]).assign(
        Date=lambda d: pd.to_datetime(d["Date"]))


def test_paper_lot_rounding_and_next_open_fill(tmp_path):
    st = Store(tmp_path / "t.db")
    b = PaperBroker(st, initial_cash=1_000_000, lot_size=100, cost_bps=0)
    prices = _prices([("2024-01-04", "A", 990, 1000, 1), ("2024-01-05", "A", 1010, 1020, 1)])
    b.start_from("2024-01-04")
    scores = pd.DataFrame({"Date": pd.to_datetime(["2024-01-04"]), "Code": ["A"], "final_score": [1.0]})
    orders = b.rebalance(scores, prices[prices["Date"] == "2024-01-04"], top_n=1)
    assert orders["Shares"].iloc[0] == 1000  # 1,000,000 / 1000円 → 1000株（100株単位）
    b.update(prices)
    o = b.orders().iloc[0]
    assert o["Status"] == "filled" and o["FillDate"] == "2024-01-05" and o["FillPrice"] == 1010
    # 資金不足分は単元単位で減額される
    assert int(b.positions()["Shares"].iloc[0]) == 900
    assert "資金不足" in o["Note"]


def test_paper_stock_split_adjusts_shares(tmp_path):
    st = Store(tmp_path / "t.db")
    b = PaperBroker(st, initial_cash=1_000_000, lot_size=100, cost_bps=0)
    prices = _prices([("2024-01-04", "A", 1000, 1000, 1), ("2024-01-05", "A", 1000, 1000, 1),
                      ("2024-01-09", "A", 500, 500, 0.5)])
    b.start_from("2024-01-04")
    scores = pd.DataFrame({"Date": pd.to_datetime(["2024-01-04"]), "Code": ["A"], "final_score": [1.0]})
    b.rebalance(scores, prices[prices["Date"] == "2024-01-04"], top_n=1)
    b.update(prices)
    assert int(b.positions()["Shares"].iloc[0]) == 2000  # 1:2 分割で 1000→2000 株
    eq = b.equity_history().iloc[-1]["Equity"]
    assert eq == pytest.approx(1_000_000)  # 分割で評価額は変わらない

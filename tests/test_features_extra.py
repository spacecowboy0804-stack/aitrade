"""追加特徴量の先読み防止・計算のテスト。"""
import numpy as np
import pandas as pd
import pytest

from jpstock.features import (ALL_FEATURES, MARGIN_PUB_LAG_BDAYS, build_dataset, feature_list,
                              group_coverage, margin_features, sector_relative, short_pos_features,
                              short_sector_features)

DATES = pd.bdate_range("2024-01-01", periods=30)


def frame(codes=("A",)):
    return pd.DataFrame([{"Date": d, "Code": c, "Vo": 1000.0} for d in DATES for c in codes])


def test_margin_uses_pubdate_plus_one_bday():
    m = pd.DataFrame({"PubDate": [DATES[5]], "Date": [DATES[2]], "Code": ["A"],
                      "LongVol": [5000.0], "ShrtVol": [1000.0]})
    out = margin_features(frame(), m).sort_values("Date").reset_index(drop=True)
    assert out.loc[:5, "margin_ratio"].isna().all()           # 公表日当日まで使えない
    assert out.loc[6, "margin_ratio"] == pytest.approx(np.log(5))  # 翌営業日から
    assert out.loc[15, "margin_long_to_vol"] == pytest.approx(5.0)


def test_margin_without_pubdate_assumes_publication_lag():
    m = pd.DataFrame({"PubDate": [pd.NaT], "Date": [DATES[0]], "Code": ["A"],
                      "LongVol": [5000.0], "ShrtVol": [1000.0]})
    out = margin_features(frame(), m).sort_values("Date").reset_index(drop=True)
    first = out["margin_ratio"].first_valid_index()
    assert first == MARGIN_PUB_LAG_BDAYS + 1


def test_short_sector_next_day_and_sector_mapping():
    r = pd.DataFrame({"Date": DATES, "S33": "0050", "SellExShortVa": 60.0,
                      "ShrtWithResVa": 30.0, "ShrtNoResVa": 10.0})
    df = frame(("A", "B"))
    out = short_sector_features(df, r, pd.Series({"A": "0050", "B": "9999"}))
    a = out[out["Code"] == "A"].sort_values("Date").reset_index(drop=True)
    assert a.loc[:2, "short_sector_ratio"].isna().all()  # 5日平均(最低3日) + 翌営業日
    assert a.loc[3, "short_sector_ratio"] == pytest.approx(0.4)
    assert out.loc[out["Code"] == "B", "short_sector_ratio"].isna().all()  # 該当業種なし


def test_short_pos_sums_latest_per_reporter_and_expires():
    sp = pd.DataFrame({
        "DiscDate": [DATES[2], DATES[4], DATES[6]], "CalcDate": [DATES[0], DATES[2], DATES[4]],
        "Code": ["A"] * 3, "SSName": ["X", "X", "Y"], "FundName": ["f", "f", "g"],
        "ShrtPosToSO": [0.010, 0.006, 0.008]})
    out = short_pos_features(frame(), sp).sort_values("Date").reset_index(drop=True)
    assert out.loc[2, "short_pos_total"] == 0.0                 # 開示日当日はまだ
    assert out.loc[3, "short_pos_total"] == pytest.approx(0.010)
    assert out.loc[5, "short_pos_total"] == pytest.approx(0.006)  # X が更新
    assert out.loc[7, "short_pos_total"] == pytest.approx(0.014)  # X + Y
    assert out.loc[7, "short_pos_n"] == 2
    long_ago = short_pos_features(frame(), sp, stale_days=1).sort_values("Date").reset_index(drop=True)
    assert long_ago.loc[20, "short_pos_total"] == 0.0           # 失効


def test_sector_relative_subtracts_sector_median():
    df = pd.DataFrame({"Date": DATES[0], "Code": ["A", "B", "C"], "ret_20": [0.1, 0.3, 0.5],
                       "ret_60": 0.0, "earn_yield": 0.0, "book_yield": 0.0, "roe": 0.0})
    out = sector_relative(df, pd.Series({"A": "1", "B": "1", "C": "2"}))
    assert list(out["ret_20_srel"]) == pytest.approx([-0.1, 0.1, 0.0])


def test_feature_list_and_unknown_group():
    assert len(feature_list([])) == 19
    assert "margin_ratio" in feature_list(["margin"])
    with pytest.raises(ValueError):
        feature_list(["nope"])


def test_build_dataset_with_sample_extras():
    from jpstock.data.sample import SampleProvider
    p = SampleProvider(n_stocks=8, n_days=300)
    c = p.universe("")
    s, e = "2000-01-01", "2100-01-01"
    listed = p.listed()
    ds = build_dataset(p.prices(c, s, e), p.fin_summary(c), 5, {
        "listed": listed, "margin": p.margin(c, s, e),
        "short_ratio": p.short_ratio(list(listed["S33"]), s, e), "short_pos": p.short_positions(c, s, e)})
    cov = group_coverage(ds)
    assert all(v > 0.5 for v in cov.values()), cov
    assert ds[ALL_FEATURES].stack().dropna().between(0, 1).all()


def test_build_dataset_without_extras_still_works():
    from jpstock.data.sample import SampleProvider
    p = SampleProvider(n_stocks=5, n_days=200)
    c = p.universe("")
    ds = build_dataset(p.prices(c, "2000-01-01", "2100-01-01"), p.fin_summary(c), 5)
    cov = group_coverage(ds)
    assert cov["base"] > 0 and cov["margin"] == 0 and cov["sector_rel"] == 0

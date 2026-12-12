"""合成データの混入除去と、合成データ用 DB の分離のテスト。"""
import pandas as pd

from jpstock import pipeline
from jpstock.config import Config
from jpstock.data.sample import SampleProvider
from jpstock.store import Store


def test_sample_uses_separate_db_and_reports(tmp_path):
    c = Config(base_dir=tmp_path)
    c.data.provider = "jquants"
    real_db, real_rep = c.db_file, c.reports_dir
    c.data.provider = "sample"
    assert c.db_file != real_db and c.db_file.name == "jpstock_sample.db"
    assert c.reports_dir == real_rep / "sample"


def test_purge_removes_mixed_sample_data(tmp_path):
    c = Config(base_dir=tmp_path)
    c.data.provider = "jquants"
    st = Store(c.db_file)  # 旧バージョンと同じく実データ用 DB に合成データを入れる
    p = SampleProvider(n_stocks=3, n_days=50)
    codes = p.universe("")
    rng = ("2000-01-01", "2100-01-01")
    st.upsert("listed", p.listed())
    st.upsert("prices", p.prices(codes, *rng))
    st.upsert("short_ratio", p.short_ratio(["3650"], *rng))
    st.write("fetch_log", pd.DataFrame({"dataset": ["prices", "prices", "short_ratio"],
                                        "key": ["SYN01", "72030", "3650"], "range": "r"}))
    st.write("scores", pd.DataFrame({"Date": ["2024-01-04"], "Code": ["SYN01"], "ml_score": [1.0]}))
    # 実データ（トヨタ）
    real = p.prices(["SYN01"], *rng).assign(Code="72030")
    st.upsert("prices", real)
    st.upsert("listed", pd.DataFrame({"Code": ["72030"], "CoName": ["トヨタ自動車"], "S33": ["3700"],
                                      "S33Nm": ["輸送用機器"], "MktNm": ["プライム"]}))
    c.reports_dir.mkdir(parents=True)
    (c.reports_dir / "validation.json").write_text("{}", encoding="utf-8")
    (c.reports_dir / "report_20241101.md").write_text("サンプル銘柄01（合成データ）", encoding="utf-8")

    prices, fin, listed, disc = pipeline.load(c)  # load 時に自動除去

    assert set(prices["Code"]) == {"72030"} and len(prices) == len(real)
    assert list(listed["Code"]) == ["72030"]
    assert not st.has("short_ratio") and not st.has("scores")
    assert list(st.read("fetch_log")["key"]) == ["72030"]
    assert not (c.reports_dir / "validation.json").exists()
    assert not (c.reports_dir / "report_20241101.md").exists()
    assert pipeline.purge_sample_data(c) == {}  # 2回目は何もしない

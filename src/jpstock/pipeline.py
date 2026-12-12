"""各処理ステップ（取得→学習/検証→スコアリング→定性分析→レポート→ペーパートレード）。"""
from __future__ import annotations

import json
import logging
import os
from datetime import date

import pandas as pd

from . import backtest, model
from .config import Config
from .data import get_provider
from .features import build_dataset, feature_list, group_coverage
from .store import Store

log = logging.getLogger(__name__)


def _store(cfg: Config) -> Store:
    return Store(cfg.db_file)


def _out(cfg: Config, name: str) -> str:
    cfg.reports_dir.mkdir(parents=True, exist_ok=True)
    return str(cfg.reports_dir / name)


def fetch(cfg: Config, end: str | None = None) -> dict:
    prov = get_provider(cfg.data.provider)
    if cfg.data.provider == "sample" or not cfg.data.codes:
        codes = prov.universe(cfg.data.universe_market)  # 合成データは独自の銘柄コード
    else:
        codes = cfg.data.codes
    end = end or date.today().strftime("%Y-%m-%d")
    st = _store(cfg)
    st.write("meta_provider", pd.DataFrame({"provider": [cfg.data.provider]}))
    n_l = st.upsert("listed", prov.listed(codes))
    n_p = st.upsert("prices", prov.prices(codes, cfg.data.start_date, end))
    n_f = st.upsert("fin_summary", prov.fin_summary(codes))
    n_d = st.upsert("disclosures", prov.disclosures(codes, cfg.data.start_date, end))
    listed = st.read("listed")
    sectors = sorted(listed["S33"].dropna().astype(str).unique()) if "S33" in listed.columns else []
    n_m = st.upsert("margin", prov.margin(codes, cfg.data.start_date, end))
    n_s = st.upsert("short_ratio", prov.short_ratio(sectors, cfg.data.start_date, end)) if sectors else 0
    n_sp = st.upsert("short_pos", prov.short_positions(codes, cfg.data.start_date, end))
    return {"codes": len(codes), "listed": n_l, "prices": n_p, "fin_summary": n_f, "disclosures": n_d,
            "margin": n_m, "short_ratio": n_s, "short_pos": n_sp}


def load(cfg: Config) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    st = _store(cfg)
    prices = st.read("prices")
    if prices.empty:
        raise RuntimeError("価格データがありません。先に `jpstock fetch` を実行してください")
    return prices, st.read("fin_summary"), st.read("listed"), st.read("disclosures")


def load_extra(cfg: Config, listed: pd.DataFrame) -> dict:
    st = _store(cfg)
    return {"listed": listed, "margin": st.read("margin"), "short_ratio": st.read("short_ratio"),
            "short_pos": st.read("short_pos")}


def dataset(cfg: Config) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    prices, fin, listed, disc = load(cfg)
    ds = build_dataset(prices, fin, cfg.model.horizon, load_extra(cfg, listed))
    cov = group_coverage(ds)
    for g in cfg.features.groups:
        if cov.get(g, 0) == 0:
            log.warning("特徴量グループ %s のデータがありません（全て欠損として学習します）", g)
    return ds, prices, fin, listed, disc


def validate(cfg: Config) -> dict:
    ds, prices, _, _, _ = dataset(cfg)
    m = cfg.model
    feats = feature_list(cfg.features.groups)
    wf = model.walk_forward(ds, m.horizon, m.train_window, m.retrain_every, m.min_train_dates, feats)
    curve, stats = backtest.run(wf.predictions, prices, cfg.backtest.top_n,
                                cfg.backtest.rebalance_every, cfg.backtest.cost_bps)
    summary = wf.summary()
    st = _store(cfg)
    st.write("predictions", wf.predictions)
    st.write("ic", wf.ic.rename("ic").reset_index().rename(columns={"index": "Date"}))
    st.write("bt_curve", curve.reset_index().rename(columns={"index": "Date"}))
    result = {"walk_forward": summary, "backtest": stats,
              "feature_groups": ["base"] + list(cfg.features.groups), "n_features": len(feats)}
    with open(_out(cfg, "validation.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    return result


def score(cfg: Config, use_llm: bool | None = None) -> tuple[pd.DataFrame, dict]:
    ds, prices, fin, listed, disc = dataset(cfg)
    scores, imp = model.score_latest(ds, cfg.model.horizon, cfg.model.train_window,
                                     feature_list(cfg.features.groups))
    st = _store(cfg)
    st.write("importance", imp.rename("gain").reset_index().rename(columns={"index": "feature"}))

    use_llm = cfg.llm.enabled if use_llm is None else use_llm
    analyses: dict = {}
    scores["sentiment"] = float("nan")
    if use_llm:
        analyses = run_llm_analysis(cfg, scores, prices, fin, listed, disc)
        for code, a in analyses.items():
            scores.loc[scores["Code"] == code, "sentiment"] = a["sentiment"]
    w = cfg.llm.sentiment_weight if analyses else 0.0
    scores["final_score"] = scores["ml_score"] + w * scores["sentiment"].fillna(0)
    scores = scores.sort_values("final_score", ascending=False)
    st.write("scores", scores[["Date", "Code", "ml_score", "sentiment", "final_score"]])
    d = f"{scores['Date'].max():%Y%m%d}"
    with open(_out(cfg, f"analyses_{d}.json"), "w", encoding="utf-8") as f:
        json.dump(analyses, f, ensure_ascii=False, indent=2)
    return scores, analyses


def compare_features(cfg: Config, groups: list[str] | None = None) -> tuple[pd.DataFrame, dict]:
    from . import compare

    ds, prices, *_ = dataset(cfg)
    m, b = cfg.model, cfg.backtest
    res, meta = compare.run(ds, prices, m.horizon, m.train_window, m.retrain_every, m.min_train_dates,
                            b.top_n, b.rebalance_every, b.cost_bps, groups)
    _store(cfg).write("feature_compare", res)
    with open(_out(cfg, "feature_compare.json"), "w", encoding="utf-8") as f:
        json.dump({"results": res.to_dict(orient="records"), **meta}, f, ensure_ascii=False, indent=2,
                  default=str)
    return res, meta


def _has_claude_credentials() -> bool:
    return bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")
                or os.environ.get("ANTHROPIC_PROFILE")
                or os.path.isdir(os.path.expanduser("~/.config/anthropic")))


def run_llm_analysis(cfg, scores, prices, fin, listed, disc) -> dict:
    from .llm.analyst import analyze
    from .llm.client import LLMError, make_client

    if not _has_claude_credentials():
        log.warning("Claude の認証情報が見つからないため定性分析をスキップします")
        return {}
    client = make_client()
    names = listed.set_index("Code") if not listed.empty else pd.DataFrame()
    out = {}
    for code in scores.head(cfg.llm.analyze_top_k)["Code"]:
        name = names["CoName"].get(code, "不明") if not names.empty else "不明"
        sector = names["S33Nm"].get(code, "不明") if not names.empty else "不明"
        ml = float(scores.loc[scores["Code"] == code, "ml_score"].iloc[0])
        try:
            out[code] = analyze(client, cfg.llm.model, cfg.llm.effort, _store(cfg), code, name, sector,
                                prices, fin, disc, ml)
            log.info("定性分析完了: %s sentiment=%+.2f", code, out[code]["sentiment"])
        except LLMError as e:
            log.error("定性分析失敗 (%s): %s", code, e)
    return out


def report(cfg: Config, scores: pd.DataFrame, analyses: dict, use_llm: bool | None = None) -> str:
    from .llm import report as rep

    st = _store(cfg)
    listed = st.read("listed")
    names = dict(zip(listed["Code"], listed["CoName"])) if not listed.empty else {}
    val = None
    try:
        with open(_out(cfg, "validation.json"), encoding="utf-8") as f:
            val = json.load(f)
    except FileNotFoundError:
        pass
    paper = paper_status(cfg) if st.has("paper_meta") else None
    wf, bt = (val or {}).get("walk_forward"), (val or {}).get("backtest")
    use_llm = cfg.llm.enabled if use_llm is None else use_llm
    text = None
    if use_llm and _has_claude_credentials():
        from .llm.client import LLMError, make_client
        try:
            text = rep.generate(make_client(), cfg.llm.model, cfg.llm.effort,
                                rep.build_context(scores, analyses, wf, bt, paper, names))
        except LLMError as e:
            log.error("Claude レポート生成に失敗。テンプレート版を出力します: %s", e)
    if text is None:
        text = rep.template(scores, analyses, wf, bt, paper, names)
    path = _out(cfg, f"report_{scores['Date'].max():%Y%m%d}.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    return path


# --- ペーパートレード --------------------------------------------------------
def _broker(cfg: Config):
    from .paper import PaperBroker
    return PaperBroker(_store(cfg), cfg.paper.initial_cash, cfg.paper.lot_size, cfg.backtest.cost_bps)


def paper_update(cfg: Config) -> dict:
    prices, *_ = load(cfg)
    b = _broker(cfg)
    if b.meta.get("last_date") is None:
        # 初回は最新日から開始（過去全期間を遡って評価しない）
        b.start_from(prices["Date"].max())
    return b.update(prices)


def paper_rebalance(cfg: Config) -> pd.DataFrame:
    prices, *_ = load(cfg)
    scores = _store(cfg).read("scores")
    if scores.empty:
        raise RuntimeError("スコアがありません。先に `jpstock score` を実行してください")
    b = _broker(cfg)
    if b.meta.get("last_date") is None:
        b.start_from(scores["Date"].max())
    return b.rebalance(scores, prices, cfg.paper.top_n)


def paper_status(cfg: Config) -> dict:
    prices, *_ = load(cfg)
    b = _broker(cfg)
    last = b.meta.get("last_date") or prices["Date"].max()
    pos = b.positions()
    eq = b.equity(prices, last)
    return {
        "評価日": str(last)[:10], "現金": round(b.meta["cash"]), "評価額合計": round(eq),
        "初期資金": b.meta["initial_cash"],
        "損益率": f"{(eq / b.meta['initial_cash'] - 1) * 100:.2f}%",
        "保有": pos.to_dict(orient="records"),
        "未約定注文数": int((b.orders()["Status"] == "pending").sum()) if not b.orders().empty else 0,
    }

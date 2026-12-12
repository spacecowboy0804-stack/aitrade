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


FLUSH_EVERY = 5  # 何銘柄ごとに DB へ途中保存するか


class PlanUnavailable(Exception):
    """契約プランでは取得できないデータ。"""


def _is_plan_error(e: Exception) -> bool:
    """400/401/403 で、本文が契約・権限に関するものなら「プラン外」とみなす。"""
    resp = getattr(e, "response", None)
    code = getattr(resp, "status_code", None)
    return code in (400, 401, 403)


def _fetch_dataset(st: Store, label: str, table: str, keys: list[str], call, rng: str,
                   required: bool) -> int:
    """keys（銘柄や業種）を 1 つずつ取得し、FLUSH_EVERY ごとに保存する。

    取得済み（fetch_log に同じ期間で記録あり）のキーは飛ばすので、中断しても続きから再開できる。
    """
    done_log = st.read("fetch_log")
    done = set()
    if not done_log.empty:
        d = done_log[(done_log["dataset"] == table) & (done_log["range"] == rng)]
        done = set(d["key"].astype(str))
    todo = [k for k in keys if k not in done]
    if not todo:
        log.info("%s: 取得済み（%d件）", label, len(keys))
        return 0
    log.info("%s: %d件を取得します（取得済み %d件はスキップ）", label, len(todo), len(keys) - len(todo))
    buf, buf_keys, total = [], [], 0

    def flush():
        nonlocal buf, buf_keys, total
        if buf:
            df = pd.concat([b for b in buf if not b.empty], ignore_index=True) if any(not b.empty for b in buf) else pd.DataFrame()
            if not df.empty:
                st.upsert(table, df)
                total += len(df)
        if buf_keys:
            row = pd.DataFrame({"dataset": table, "key": buf_keys, "range": rng})
            old = st.read("fetch_log")
            st.write("fetch_log", pd.concat([old, row], ignore_index=True) if not old.empty else row)
        buf, buf_keys = [], []

    for i, k in enumerate(todo, 1):
        try:
            buf.append(call(k))
        except Exception as e:  # noqa: BLE001
            flush()  # ここまでの分は保存する
            if _is_plan_error(e):
                msg = f"{label}は取得できませんでした（契約プラン外の可能性）: {e}"
                if required:
                    raise RuntimeError(msg) from e
                log.warning(msg)
                return total
            raise
        buf_keys.append(k)
        log.info("%s: %d/%d %s", label, i, len(todo), k)
        if i % FLUSH_EVERY == 0:
            flush()
    flush()
    return total


SAMPLE_PREFIX = "SYN"
DERIVED_TABLES = ["scores", "predictions", "ic", "bt_curve", "importance", "feature_compare"]


def purge_sample_data(cfg: Config) -> dict:
    """以前のバージョンで実データの DB に混入した合成データ（SYN 銘柄）を取り除く。

    合成データの業種別空売り比率は実在の業種コードで作られていて実データと区別できないため、
    short_ratio は表ごと削除する（次回の fetch で取り直す）。
    検証結果・スコアなど合成データから計算された結果も削除する。
    """
    if cfg.data.provider == "sample":
        return {}
    st = _store(cfg)
    listed = st.read("listed")
    prices = st.read("prices")
    found = any(not d.empty and "Code" in d.columns and d["Code"].str.startswith(SAMPLE_PREFIX).any()
                for d in (listed, prices))
    if not found:
        return {}
    log.warning("データベースに合成データ（%s銘柄）が混ざっていたため取り除きます", SAMPLE_PREFIX)
    removed = {}
    for t in ["listed", "prices", "fin_summary", "disclosures", "margin", "short_pos"]:
        df = st.read(t)
        if df.empty or "Code" not in df.columns:
            continue
        mask = df["Code"].str.startswith(SAMPLE_PREFIX)
        if mask.any():
            st.write(t, df[~mask])
            removed[t] = int(mask.sum())
    st.drop("short_ratio")
    removed["short_ratio"] = "表ごと削除"
    fl = st.read("fetch_log")
    if not fl.empty:
        keep = ~(fl["key"].astype(str).str.startswith(SAMPLE_PREFIX) | (fl["dataset"] == "short_ratio"))
        st.write("fetch_log", fl[keep])
    for t in DERIVED_TABLES:
        st.drop(t)
    if any(t.startswith("paper_") for t in st.tables()):
        pos, orders = st.read("paper_positions"), st.read("paper_orders")
        if any(not d.empty and d["Code"].astype(str).str.startswith(SAMPLE_PREFIX).any() for d in (pos, orders)):
            for t in ["paper_meta", "paper_positions", "paper_orders", "paper_equity"]:
                st.drop(t)
            removed["paper"] = "ペーパートレード記録を削除"
    # 合成データから作られたレポート類
    rd = cfg.reports_dir
    for pat in ["validation.json", "feature_compare.json", "analyses_*.json", "report_*.md"]:
        for f in rd.glob(pat):
            try:
                txt = f.read_text(encoding="utf-8")
            except OSError:
                continue
            if f.name in ("validation.json", "feature_compare.json") or SAMPLE_PREFIX in txt or "合成データ" in txt:
                f.unlink()
    return removed


def fetch(cfg: Config, end: str | None = None) -> dict:
    purge_sample_data(cfg)
    prov = get_provider(cfg.data.provider, cfg.data.requests_per_minute)
    if cfg.data.provider == "sample" or not cfg.data.codes:
        codes = prov.universe(cfg.data.universe_market)  # 合成データは独自の銘柄コード
    else:
        codes = list(cfg.data.codes)
    start = cfg.data.start_date
    end = end or cfg.data.end_date or date.today().strftime("%Y-%m-%d")
    rng = f"{start}~{end}"
    st = _store(cfg)
    st.write("meta_provider", pd.DataFrame({"provider": [cfg.data.provider]}))

    n_datasets = 2 + (4 if cfg.data.fetch_extras else 0)
    if cfg.data.provider == "jquants":
        est = (len(codes) * n_datasets + 20) / cfg.data.requests_per_minute * 1.1
        log.warning("最大およそ %.0f 分かかります（%d銘柄、上限 %g リクエスト/分）。"
                    "中断しても、もう一度実行すれば続きから再開します。", est, len(codes),
                    cfg.data.requests_per_minute)

    out = {"codes": len(codes), "range": rng}
    out["listed"] = st.upsert("listed", prov.listed(codes))
    out["prices"] = _fetch_dataset(st, "株価", "prices", codes,
                                   lambda c: prov.prices([c], start, end), rng, required=True)
    out["fin_summary"] = _fetch_dataset(st, "財務サマリ", "fin_summary", codes,
                                        lambda c: prov.fin_summary([c]), rng, required=False)
    if cfg.data.fetch_extras:
        out["disclosures"] = _fetch_dataset(st, "適時開示", "disclosures", codes,
                                            lambda c: prov.disclosures([c], start, end), rng, required=False)
        out["margin"] = _fetch_dataset(st, "信用取引残高", "margin", codes,
                                       lambda c: prov.margin([c], start, end), rng, required=False)
        listed = st.read("listed")
        sectors = sorted(listed["S33"].dropna().astype(str).unique()) if "S33" in listed.columns else []
        out["short_ratio"] = _fetch_dataset(st, "業種別空売り比率", "short_ratio", sectors,
                                            lambda s: prov.short_ratio([s], start, end), rng, required=False)
        out["short_pos"] = _fetch_dataset(st, "空売り残高報告", "short_pos", codes,
                                          lambda c: prov.short_positions([c], start, end), rng, required=False)
    if hasattr(prov, "session"):
        out["api_requests"] = prov.session.count
    return out


def load(cfg: Config) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    purge_sample_data(cfg)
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


# --- 銘柄スクリーニング -----------------------------------------------------
def screen_fetch(cfg: Config) -> dict:
    """スクリーニング用データを日付単位でまとめて取得する（全上場銘柄）。

    無料プラン（5リクエスト/分）でもリクエスト数が lookback_days + 数十回で済むよう、
    銘柄ごとではなく「1日分の全銘柄」を取得する。中断しても続きから再開する。
    """
    prov = get_provider(cfg.data.provider, cfg.data.requests_per_minute)
    st = _store(cfg)
    end = pd.Timestamp(cfg.data.end_date or date.today())
    sc = cfg.screen
    if cfg.data.provider == "jquants":
        est = (sc.lookback_days + sc.price_days + 10) / cfg.data.requests_per_minute * 1.1
        log.warning("最大およそ %.0f 分かかります。中断しても、もう一度実行すれば続きから再開します。", est)
    st.write("scr_listed", prov.all_listed())

    # 株価: end から遡って、データのある日を price_days 日分
    got, tried, d = [], 0, end
    done = st.read("fetch_log")
    done_px = set(done.loc[done["dataset"] == "scr_prices", "key"]) if not done.empty else set()
    while len(got) < sc.price_days and tried < sc.price_days + 15:
        key = d.strftime("%Y-%m-%d")
        if d.weekday() < 5:
            tried += 1
            if key in done_px:
                got.append(key)
            else:
                df = prov.prices_on(key)
                if not df.empty:
                    st.upsert("scr_prices", df)
                    got.append(key)
                    row = pd.DataFrame({"dataset": ["scr_prices"], "key": [key], "range": ["screen"]})
                    old = st.read("fetch_log")
                    st.write("fetch_log", pd.concat([old, row], ignore_index=True) if not old.empty else row)
                log.info("株価（全銘柄）: %s %s", key, "あり" if not df.empty else "なし（休場日など）")
        d -= pd.Timedelta(days=1)
    # 古い株価は削除（直近 price_days 日だけ使う）
    px = st.read("scr_prices")
    if not px.empty:
        st.write("scr_prices", px[px["Date"].isin(pd.to_datetime(got))])

    # 財務サマリ: 直近 lookback_days 営業日の開示日ごと
    days = [x.strftime("%Y-%m-%d") for x in pd.bdate_range(end=end, periods=sc.lookback_days)][::-1]
    n_fin = _fetch_dataset(st, "財務サマリ（全銘柄・日付別）", "scr_fin", days,
                           lambda k: prov.fin_on(k), "screen", required=True)
    out = {"price_dates": sorted(got), "fin_rows_added": n_fin,
           "fin_from": days[-1], "fin_to": days[0]}
    if hasattr(prov, "session"):
        out["api_requests"] = prov.session.count
    return out


def screen(cfg: Config, overrides: dict | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """指標を計算して条件で絞り込む。戻り値: (全銘柄の指標, 条件を満たす銘柄)"""
    from dataclasses import asdict

    from .research import screen as scr

    st = _store(cfg)
    prices, fin, listed = st.read("scr_prices"), st.read("scr_fin"), st.read("scr_listed")
    if prices.empty or fin.empty:
        raise RuntimeError("スクリーニング用データがありません。先に `jpstock screen-fetch` を実行してください")
    metrics = scr.compute_metrics(prices, fin, listed)
    crit = asdict(cfg.screen) | (overrides or {})
    hits = scr.apply_filters(metrics, crit, cfg.screen.markets).sort_values("roe", ascending=False)
    st.write("scr_metrics", metrics)
    path = _out(cfg, f"screen_{metrics['price_date'].max():%Y%m%d}.csv")
    hits.rename(columns=scr.METRIC_LABELS).to_csv(path, index=False, encoding="utf-8-sig")  # Excel で開ける
    return metrics, hits

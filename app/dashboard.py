"""Streamlit ダッシュボード。起動: streamlit run app/dashboard.py"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from jpstock.config import load_config  # noqa: E402
from jpstock.store import Store  # noqa: E402

BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#666666"  # dataviz 既定パレット 系列1・2

st.set_page_config(page_title="日本株 AI 投資情報システム", layout="wide")
import os  # noqa: E402
cfg = load_config(os.environ.get("JPSTOCK_CONFIG", ROOT / "config.toml"))
store = Store(cfg.db_file)


@st.cache_data(ttl=60)
def read(table: str) -> pd.DataFrame:
    return store.read(table)


def line(df: pd.DataFrame, x: str, cols: dict[str, str], y_title: str, fmt: str = ".2f"):
    """cols: {列名: 表示名}。1系列なら凡例なし、2系列なら凡例 + 色は固定順。"""
    long = df[[x] + list(cols)].melt(x, var_name="series", value_name="value")
    long["series"] = long["series"].map(cols)
    names = list(cols.values())
    colors = [BLUE, ORANGE][: len(names)]
    span_days = (df[x].max() - df[x].min()).days
    xfmt = "%Y-%m" if span_days > 365 else "%m/%d"
    hover = alt.selection_point(fields=[x], nearest=True, on="pointerover", empty=False)
    base = alt.Chart(long).encode(
        x=alt.X(f"{x}:T", title=None, axis=alt.Axis(grid=False, format=xfmt, labelOverlap=True)),
        y=alt.Y("value:Q", title=y_title, scale=alt.Scale(zero=False), axis=alt.Axis(gridOpacity=0.3)),
        color=alt.Color("series:N", scale=alt.Scale(domain=names, range=colors),
                        legend=alt.Legend(title=None, orient="top") if len(names) > 1 else None),
    )
    lines = base.mark_line(strokeWidth=2)
    rule = alt.Chart(long).mark_rule(color=GRAY, opacity=0.5).encode(
        x=f"{x}:T",
        tooltip=[alt.Tooltip(f"{x}:T", title="日付", format="%Y-%m-%d"), "series:N",
                 alt.Tooltip("value:Q", title=y_title, format=fmt)],
    ).transform_filter(hover)
    pts = base.mark_point(size=60, filled=True).encode(
        opacity=alt.condition(hover, alt.value(1), alt.value(0))).add_params(hover)
    return (lines + pts + rule).properties(height=320)


st.title("日本株 AI 投資情報システム")
meta = read("meta_provider")
if not meta.empty and meta["provider"].iloc[0] == "sample":
    st.warning("現在表示しているのは **合成データ（sample）** です。実在銘柄・実際の株価ではありません。")
tab_e, tab_s, tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["決算要約", "スクリーニング", "スコア(参考)", "検証・バックテスト", "ペーパートレード", "銘柄", "レポート"])

# ---------------------------------------------------------------- 決算要約
with tab_e:
    earn = read("earnings")
    if earn.empty:
        st.info("決算短信のPDFを `inbox` フォルダに入れて `jpstock earnings` を実行すると、ここに要約が表示されます。")
    else:
        earn = earn.sort_values("processed_at", ascending=False)
        c1, c2 = st.columns([1, 2])
        companies = ["すべて"] + sorted(earn["company"].unique().tolist())
        who = c1.selectbox("会社", companies)
        view = earn if who == "すべて" else earn[earn["company"] == who]
        pick = c2.selectbox("決算", view.index, format_func=lambda i: (
            f"{view.at[i, 'company']}（{view.at[i, 'code']}） {view.at[i, 'period']} ／ {view.at[i, 'file']}"))
        md = Path(view.at[pick, "md"])
        if md.exists():
            st.markdown(md.read_text(encoding="utf-8"))
        else:
            st.warning(f"要約ファイルが見つかりません: {md}")
        st.caption(f"処理済み {len(earn)} 件 ／ 費用の目安 合計 約${earn['usd'].astype(float).sum():.2f}")

# ---------------------------------------------------------------- スクリーニング
with tab_s:
    from jpstock.research.screen import METRIC_LABELS, apply_filters
    sm = read("scr_metrics")
    if sm.empty:
        st.info("`jpstock screen-fetch` → `jpstock screen` を実行すると、ここで条件を変えながら銘柄を絞り込めます。")
    else:
        pdate = pd.to_datetime(sm["price_date"]).max()
        st.caption(f"株価の日付: {pdate:%Y-%m-%d}（J-Quants の契約プランにより実際より遅れている場合があります）"
                   f" ／ 対象 {len(sm):,} 銘柄。指標が欠けている銘柄は、その条件では除外されます。")
        sc = cfg.screen

        def dv(v, none):  # config で None（条件なし）の場合の初期値
            return float(v) if v is not None else none
        c1, c2, c3, c4 = st.columns(4)
        crit = {
            "min_market_cap": c1.number_input("時価総額 以上(億円)", 0.0, value=dv(sc.min_market_cap, 0.0), step=100.0),
            "min_turnover": c1.number_input("売買代金 以上(億円/日)", 0.0, value=dv(sc.min_turnover, 0.0), step=0.5),
            "max_per": c2.number_input("予想PER 以下", 0.0, value=dv(sc.max_per, 1000.0), step=1.0),
            "max_pbr": c2.number_input("PBR 以下", 0.0, value=dv(sc.max_pbr, 100.0), step=0.1),
            "min_roe": c3.number_input("実績ROE 以上(%)", -100.0, value=dv(sc.min_roe, -1.0) * 100, step=1.0) / 100,
            "min_equity_ratio": c3.number_input("自己資本比率 以上(%)", 0.0, value=dv(sc.min_equity_ratio, 0.0) * 100,
                                                step=5.0) / 100,
            "min_div_yield": c4.number_input("予想配当利回り 以上(%)", 0.0, value=dv(sc.min_div_yield, 0.0) * 100,
                                             step=0.5) / 100,
        }
        mkts = sorted(sm["MktNm"].dropna().unique().tolist())
        msel = c4.multiselect("市場", mkts, default=mkts)
        hit = apply_filters(sm[sm["MktNm"].isin(msel)], crit)
        st.markdown(f"**該当 {len(hit):,} 銘柄**（全 {len(sm):,} 銘柄中）")
        show = hit.copy()
        for c in ["roe", "roe_fcst", "equity_ratio", "div_yield", "op_margin", "np_growth"]:
            show[c] = show[c] * 100
        show = show.rename(columns={"Code": "コード", "CoName": "銘柄名", "S33Nm": "業種", "MktNm": "市場",
                                    "C": "株価", "fin_date": "最終開示日",
                                    **{k: v + ("(%)" if k in ("roe", "roe_fcst", "equity_ratio", "div_yield",
                                                              "op_margin", "np_growth") else "")
                                       for k, v in METRIC_LABELS.items()}})
        show = show.drop(columns=["Mkt", "price_date"]).sort_values("予想配当利回り(%)", ascending=False)
        st.dataframe(show, width="stretch", hide_index=True,
                     column_config={c: st.column_config.NumberColumn(format="%.1f")
                                    for c in show.columns if c not in ("コード", "銘柄名", "業種", "市場", "最終開示日")})
        st.download_button("CSVで保存", show.to_csv(index=False).encode("utf-8-sig"),
                           file_name=f"screen_{pdate:%Y%m%d}.csv", mime="text/csv")
        st.caption("スクリーニングは条件に合う銘柄の一覧で、将来の値上がりを示すものではありません。")

if read("prices").empty:
    with tab1:
        st.info("データがありません。`jpstock fetch` を実行してください。")
    st.stop()

listed = read("listed")
names = dict(zip(listed["Code"], listed["CoName"])) if not listed.empty else {}

# ---------------------------------------------------------------- スコア
with tab1:
    sc = read("scores")
    if sc.empty:
        st.info("`jpstock score` を実行するとスコアが表示されます。")
    else:
        st.subheader(f"最新スコア（{sc['Date'].max():%Y-%m-%d} 終値時点）")
        sc = sc.assign(銘柄名=sc["Code"].map(names)).sort_values("final_score", ascending=False)
        st.dataframe(sc[["Code", "銘柄名", "ml_score", "sentiment", "final_score"]].rename(columns={
            "Code": "コード", "ml_score": "MLスコア", "sentiment": "Claudeセンチメント", "final_score": "総合スコア"}),
            hide_index=True, width="stretch")
        files = sorted(glob.glob(str(cfg.reports_dir / "analyses_*.json")))
        an = json.load(open(files[-1], encoding="utf-8")) if files else {}
        if an:
            st.subheader("Claude 定性分析")
            for code, a in an.items():
                with st.expander(f"{code} {names.get(code, '')}  sentiment {a['sentiment']:+.2f}（確信度 {a['confidence']}）"):
                    st.write(a["summary"])
                    c1, c2, c3 = st.columns(3)
                    c1.markdown("**好材料**\n" + "\n".join(f"- {x}" for x in a["positives"]))
                    c2.markdown("**リスク**\n" + "\n".join(f"- {x}" for x in a["risks"]))
                    c3.markdown("**不明点**\n" + "\n".join(f"- {x}" for x in a["unknowns"]))
                    st.caption("根拠: " + " / ".join(a["evidence"]))
        imp = read("importance")
        if not imp.empty:
            st.subheader("特徴量の重要度（gain）")
            st.altair_chart(alt.Chart(imp.head(12)).mark_bar(color=BLUE, cornerRadiusEnd=4, size=14).encode(
                x=alt.X("gain:Q", title="gain", axis=alt.Axis(gridOpacity=0.3)),
                y=alt.Y("feature:N", sort="-x", title=None),
                tooltip=["feature", alt.Tooltip("gain:Q", format=",.1f")]), width="stretch")

# ---------------------------------------------------------------- 検証
with tab2:
    vpath = cfg.reports_dir / "validation.json"
    if not vpath.exists():
        st.info("`jpstock validate` を実行するとウォークフォワード検証結果が表示されます。")
    else:
        v = json.loads(vpath.read_text(encoding="utf-8"))
        wf, bt = v["walk_forward"], v["backtest"]
        c = st.columns(5)
        c[0].metric("平均IC", f"{wf['ic_mean']:.3f}")
        c[1].metric("IC IR", f"{wf['ic_ir']:.2f}")
        c[2].metric("戦略 CAGR", f"{bt['strategy']['cagr']:.1%}", f"ベンチ {bt['benchmark']['cagr']:.1%}", delta_color="off")
        c[3].metric("シャープレシオ", f"{bt['strategy']['sharpe']:.2f}")
        c[4].metric("最大ドローダウン", f"{bt['strategy']['max_drawdown']:.1%}")
        st.caption(f"期間 {bt['period']}／リバランス {bt['n_rebalances']} 回／片道コスト {cfg.backtest.cost_bps}bps。"
                   "ベンチマークはユニバース等金額。シャープは無リスク金利 0 で計算。")
        curve = read("bt_curve")
        if not curve.empty:
            curve["Date"] = pd.to_datetime(curve["Date"])
            st.altair_chart(line(curve, "Date", {"strategy": "戦略（上位N銘柄）", "benchmark": "ベンチマーク"},
                                 "累積資産（初期=1）"), width="stretch")
        ic = read("ic")
        if not ic.empty:
            ic["Date"] = pd.to_datetime(ic["Date"])
            ic["ic_60"] = ic["ic"].rolling(60, min_periods=20).mean()
            st.markdown("**予測精度（IC: 予測順位と実績リターン順位の相関）60日移動平均**")
            st.altair_chart(line(ic.dropna(), "Date", {"ic_60": "IC 60日移動平均"}, "IC", ".3f"),
                            width="stretch")
        cmp_path = cfg.reports_dir / "feature_compare.json"
        if cmp_path.exists():
            cmp = json.loads(cmp_path.read_text(encoding="utf-8"))
            st.subheader("特徴量グループの比較（jpstock compare）")
            res = pd.DataFrame(cmp["results"])
            res["t_stat"] = pd.to_numeric(res["t_stat"], errors="coerce")
            st.dataframe(res[["variant", "n_features", "ic_mean", "ic_diff_vs_base", "t_stat", "n_independent",
                              "excess_annual_return", "verdict"]].rename(columns={
                "variant": "構成", "n_features": "特徴量数", "ic_mean": "平均IC", "ic_diff_vs_base": "ICの差(対base)",
                "t_stat": "t値", "n_independent": "独立な比較日数", "excess_annual_return": "年率超過リターン",
                "verdict": "判定"}).style.format({"平均IC": "{:+.4f}", "ICの差(対base)": "{:+.4f}", "t値": "{:+.2f}",
                                               "年率超過リターン": "{:+.1%}"}, na_rep=""),
                hide_index=True, width="stretch")
            st.caption(cmp["note"] + f"　現在の設定で使用中: base + {cfg.features.groups or 'なし'}")
            for g, why in cmp.get("skipped", {}).items():
                st.caption(f"スキップ: {g} — {why}")
        st.info("バックテストは過去データによる模擬結果です。将来の成果を保証しません。"
                "Claude の定性分析は先読みバイアスを避けるためバックテストには含めていません。")

# ---------------------------------------------------------------- ペーパー
with tab3:
    eqh = read("paper_equity")
    if eqh.empty:
        st.info("`jpstock paper rebalance` → `jpstock paper update` で開始します。")
    else:
        eqh["Date"] = pd.to_datetime(eqh["Date"])
        init = cfg.paper.initial_cash
        last = eqh.iloc[-1]
        c = st.columns(3)
        c[0].metric("評価額", f"{last['Equity']:,.0f} 円", f"{last['Equity'] / init - 1:+.2%}")
        c[1].metric("現金", f"{last['Cash']:,.0f} 円")
        c[2].metric("株式評価額", f"{last['MarketValue']:,.0f} 円")
        st.altair_chart(line(eqh, "Date", {"Equity": "評価額"}, "円", ",.0f"), width="stretch")
        st.subheader("保有銘柄")
        pos = read("paper_positions")
        st.dataframe(pos.assign(銘柄名=pos["Code"].map(names)), hide_index=True, width="stretch")
        st.subheader("注文履歴")
        st.dataframe(read("paper_orders").sort_values("OrderId", ascending=False), hide_index=True, width="stretch")

# ---------------------------------------------------------------- 銘柄
with tab4:
    px = read("prices")
    codes = sorted(px["Code"].unique())
    code = st.selectbox("銘柄", codes, format_func=lambda c: f"{c} {names.get(c, '')}")
    one = px[px["Code"] == code].sort_values("Date")
    st.altair_chart(line(one, "Date", {"AdjC": "調整後終値"}, "円", ",.0f"), width="stretch")
    fin = read("fin_summary")
    if not fin.empty:
        st.subheader("財務サマリ")
        st.dataframe(fin[fin["Code"] == code].sort_values("DiscDate", ascending=False), hide_index=True,
                     width="stretch")
    disc = read("disclosures")
    if not disc.empty:
        st.subheader("適時開示")
        st.dataframe(disc[disc["Code"] == code].sort_values("DiscDate", ascending=False)[["DiscDate", "Title"]],
                     hide_index=True, width="stretch")

# ---------------------------------------------------------------- レポート
with tab5:
    reps = sorted(glob.glob(str(cfg.reports_dir / "report_*.md")), reverse=True)
    if not reps:
        st.info("`jpstock report` を実行するとレポートが表示されます。")
    else:
        sel = st.selectbox("レポート", reps, format_func=lambda p: Path(p).name)
        st.markdown(Path(sel).read_text(encoding="utf-8"))

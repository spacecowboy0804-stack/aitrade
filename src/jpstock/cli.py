"""コマンドラインインターフェース。

例:
  jpstock fetch                 # データ取得
  jpstock validate              # ウォークフォワード検証 + バックテスト
  jpstock score                 # 最新スコア + Claude 定性分析
  jpstock report                # 日次レポート生成
  jpstock compare               # 特徴量グループの追加効果を比較
  jpstock screen-fetch          # スクリーニング用データ取得（全上場銘柄）
  jpstock screen                # 条件で銘柄を絞り込み
  jpstock earnings              # inbox/ の決算短信PDFを Claude で要約
  jpstock paper update|rebalance|status
  jpstock daily                 # 日次バッチ（fetch→paper update→score→paper rebalance→report）
"""
from __future__ import annotations

import argparse
import json
import logging
import sys

import pandas as pd

from . import pipeline
from .config import load_config


def _print(obj) -> None:
    print(json.dumps(obj, ensure_ascii=False, indent=2, default=str))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="jpstock", description="AI 日本株 投資情報システム")
    ap.add_argument("-c", "--config", default="config.toml")
    ap.add_argument("--provider", help="config の data.provider を上書き (jquants / sample)")
    ap.add_argument("--no-llm", action="store_true", help="Claude を使わない")
    ap.add_argument("-v", "--verbose", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch")
    f.add_argument("--end", help="取得終了日 YYYY-MM-DD")
    sub.add_parser("validate")
    sub.add_parser("score")
    sub.add_parser("report")
    cp = sub.add_parser("compare", help="特徴量グループの追加効果を比較")
    cp.add_argument("--groups", nargs="*", help="比較するグループ（省略時は全て）")
    sub.add_parser("screen-fetch", help="スクリーニング用データ取得")
    sub.add_parser("screen", help="条件で銘柄を絞り込み")
    ep = sub.add_parser("earnings", help="決算短信PDFを要約")
    ep.add_argument("files", nargs="*", help="PDFファイル（省略時は inbox/ の未処理PDFすべて）")
    p = sub.add_parser("paper")
    p.add_argument("action", choices=["update", "rebalance", "status"])
    d = sub.add_parser("daily")
    d.add_argument("--end", help="取得終了日 YYYY-MM-DD")
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        datefmt="%H:%M:%S",
                        format="%(asctime)s %(levelname)s: %(message)s")
    cfg = load_config(args.config)
    if args.provider:
        cfg.data.provider = args.provider
    use_llm = False if args.no_llm else None

    try:
        if args.cmd == "fetch":
            _print(pipeline.fetch(cfg, args.end))
        elif args.cmd == "validate":
            _print(pipeline.validate(cfg))
        elif args.cmd == "score":
            scores, analyses = pipeline.score(cfg, use_llm)
            print(scores[["Code", "ml_score", "sentiment", "final_score"]].head(15).to_string(index=False))
            if analyses:
                print(f"\n定性分析: {len(analyses)} 銘柄（reports/analyses_*.json）")
        elif args.cmd == "report":
            st = pipeline._store(cfg)
            scores = st.read("scores")
            if scores.empty:
                scores, analyses = pipeline.score(cfg, use_llm)
            else:
                import glob
                files = sorted(glob.glob(str(cfg.reports_dir / "analyses_*.json")))
                analyses = json.load(open(files[-1], encoding="utf-8")) if files else {}
            print(pipeline.report(cfg, scores, analyses, use_llm))
        elif args.cmd == "compare":
            res, meta = pipeline.compare_features(cfg, args.groups)
            show = res.assign(**{c: res[c].map(lambda v: f"{v:+.4f}") for c in ["ic_mean", "ic_diff_vs_base"]},
                              excess_annual_return=res["excess_annual_return"].map(lambda v: f"{v:+.1%}"),
                              t_stat=res["t_stat"].map(lambda v: "" if pd.isna(v) else f"{v:+.2f}"))
            print(show[["variant", "n_features", "ic_mean", "ic_diff_vs_base", "t_stat", "n_independent",
                        "excess_annual_return", "verdict"]].to_string(index=False))
            for g, why in meta["skipped"].items():
                print(f"スキップ: {g} — {why}")
            print("\n" + meta["note"])
            print("結果: reports/feature_compare.json。採用するグループは config.toml の [features] groups に追加してください。")
        elif args.cmd == "screen-fetch":
            _print(pipeline.screen_fetch(cfg))
        elif args.cmd == "screen":
            from .research.screen import METRIC_LABELS
            metrics, hits = pipeline.screen(cfg)
            print(f"基準日: 株価 {metrics['price_date'].max():%Y-%m-%d}／対象 {len(metrics)} 銘柄 → "
                  f"条件を満たす銘柄 {len(hits)}")
            show = hits[["Code", "CoName", "S33Nm", "market_cap", "per", "pbr", "roe", "equity_ratio",
                         "div_yield"]].head(30).rename(columns=METRIC_LABELS)
            with pd.option_context("display.width", 200, "display.max_columns", 20):
                print(show.round(3).to_string(index=False))
            print("\n全件は reports/screen_*.csv（Excel で開けます）。条件は config.toml の [screen] で変更。")
        elif args.cmd == "earnings":
            from .research import earnings
            res = earnings.run(cfg, args.files)
            for r in res:
                print(f"{r['status']}: {r['file']} {r.get('company', '')} {r.get('period', '')} {r.get('md', '')}")
            spent = sum(r.get("usd", 0.0) for r in res)
            if spent:
                print(f"Claude API 費用の目安: 約${spent:.2f}（公表単価からの概算）")
            if not res:
                print("処理するPDFがありません。inbox フォルダに決算短信のPDFを入れてください。")
        elif args.cmd == "paper":
            if args.action == "update":
                _print(pipeline.paper_update(cfg))
            elif args.action == "rebalance":
                print(pipeline.paper_rebalance(cfg).to_string(index=False))
            else:
                _print(pipeline.paper_status(cfg))
        elif args.cmd == "daily":
            _print(pipeline.fetch(cfg, args.end))
            _print(pipeline.paper_update(cfg))
            scores, analyses = pipeline.score(cfg, use_llm)
            print(pipeline.paper_rebalance(cfg).to_string(index=False))
            print(pipeline.report(cfg, scores, analyses, use_llm))
    except RuntimeError as e:
        print(f"エラー: {e}", file=sys.stderr)
        return 1
    except Exception as e:  # noqa: BLE001
        import requests
        if isinstance(e, requests.exceptions.RetryError):
            print("エラー: J-Quants のレートリミット（1分あたりのリクエスト上限）を超えました。"
                  "数分待ってから再実行してください（取得済みの分は保存されており、続きから再開します）。"
                  "config.toml の requests_per_minute が契約プランの上限以下か確認してください。", file=sys.stderr)
            return 1
        if isinstance(e, requests.exceptions.HTTPError) and getattr(e.response, "status_code", None) == 429:
            print("エラー: J-Quants のレートリミットを超え、待って再試行しても解消しませんでした。"
                  "5分ほど待ってから再実行してください（取得済みの分は保存されており、続きから再開します）。",
                  file=sys.stderr)
            return 1
        if isinstance(e, requests.exceptions.HTTPError):
            print(f"エラー: J-Quants API がエラーを返しました: {e}", file=sys.stderr)
            return 1
        if isinstance(e, requests.exceptions.ConnectionError):
            print("エラー: J-Quants API に接続できませんでした。ネットワークを確認してください。", file=sys.stderr)
            return 1
        raise
    return 0


if __name__ == "__main__":
    sys.exit(main())

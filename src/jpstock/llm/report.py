"""日次レポートの生成（Claude による文章化、または API 無しのテンプレート版）。"""
from __future__ import annotations

import json

import pandas as pd

from .client import complete_text

SYSTEM = """あなたは日本株運用チームのレポート担当です。与えられたシステム出力（MLスコア、定性分析、バックテスト結果、ペーパートレード状況）だけを使って、日本語の日次レポートを Markdown で作成します。

厳守事項:
- 入力に無い情報（市況ニュース、指数の動き等）を書かないこと。不明なものは「不明」と書くこと。
- 数値は入力の値をそのまま引用すること。
- バックテスト結果は過去の模擬結果であり将来の成果を保証しないこと、本レポートは投資助言ではないことを末尾に明記すること。
- 構成: 1. サマリ（3行）2. 注目銘柄（上位銘柄ごとにスコア・定性分析の要点・主なリスク）3. モデルの検証状況 4. ペーパートレード状況 5. 留意事項"""


def build_context(scores: pd.DataFrame, analyses: dict, wf_summary: dict | None,
                  bt_stats: dict | None, paper: dict | None, names: dict) -> str:
    top = scores.head(10).copy()
    top["name"] = top["Code"].map(names)
    cols = [c for c in ["Code", "name", "ml_score", "sentiment", "final_score"] if c in top.columns]
    return json.dumps({
        "基準日": f"{scores['Date'].max():%Y-%m-%d}",
        "上位銘柄": top[cols].round(4).to_dict(orient="records"),
        "定性分析": analyses,
        "ウォークフォワード検証(IC)": wf_summary,
        "バックテスト": bt_stats,
        "ペーパートレード": paper,
    }, ensure_ascii=False, indent=1, default=str)


def generate(client, model: str, effort: str, context: str) -> str:
    return complete_text(client, model, effort, SYSTEM, f"以下のシステム出力からレポートを作成してください。\n\n```json\n{context}\n```")


def template(scores: pd.DataFrame, analyses: dict, wf_summary: dict | None,
             bt_stats: dict | None, paper: dict | None, names: dict) -> str:
    """Claude を使わない場合の定型レポート。"""
    d = f"{scores['Date'].max():%Y-%m-%d}"
    lines = [f"# 日本株 AI スコアリング日次レポート（{d}）", "", "## 上位銘柄", "",
             "| 順位 | コード | 銘柄名 | MLスコア | センチメント | 総合スコア |", "|---|---|---|---|---|---|"]
    for i, r in enumerate(scores.head(10).itertuples(), 1):
        s = getattr(r, "sentiment", float("nan"))
        lines.append(f"| {i} | {r.Code} | {names.get(r.Code, '')} | {r.ml_score:.3f} | "
                     f"{'' if pd.isna(s) else f'{s:+.2f}'} | {r.final_score:.3f} |")
    if analyses:
        lines += ["", "## 定性分析（Claude）"]
        for code, a in analyses.items():
            lines += ["", f"### {code} {names.get(code, '')}", a.get("summary", ""),
                      f"- 確信度: {a.get('confidence')}",
                      "- 好材料: " + " / ".join(a.get("positives", [])),
                      "- リスク: " + " / ".join(a.get("risks", [])),
                      "- 不明点: " + " / ".join(a.get("unknowns", []))]
    if wf_summary:
        lines += ["", "## モデル検証（ウォークフォワード）", "", "```", json.dumps(wf_summary, ensure_ascii=False, indent=1), "```"]
    if bt_stats:
        lines += ["", "## バックテスト", "", "```", json.dumps(bt_stats, ensure_ascii=False, indent=1, default=str), "```"]
    if paper:
        lines += ["", "## ペーパートレード", "", "```", json.dumps(paper, ensure_ascii=False, indent=1, default=str), "```"]
    lines += ["", "---", "※ バックテストは過去データによる模擬結果であり、将来の成果を保証しません。本レポートは投資助言ではありません。"]
    return "\n".join(lines)

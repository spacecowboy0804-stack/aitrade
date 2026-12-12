"""Claude API 呼び出しの共通処理。

認証: 環境変数 ANTHROPIC_API_KEY（または `ant auth login` のプロファイル）。
安全分類器による拒否 (stop_reason == "refusal") 時はサーバ側フォールバックで別モデルが応答する。
"""
from __future__ import annotations

import json
import logging

import anthropic

log = logging.getLogger(__name__)
FALLBACK_BETA = "server-side-fallback-2026-07-01"


class LLMError(RuntimeError):
    pass


def make_client() -> anthropic.Anthropic:
    return anthropic.Anthropic(max_retries=3)


def _text(resp) -> str:
    if resp.stop_reason == "refusal":
        raise LLMError(f"モデルが応答を拒否しました: {getattr(resp, 'stop_details', None)}")
    if resp.stop_reason == "max_tokens":
        raise LLMError("出力が max_tokens で打ち切られました")
    return "".join(b.text for b in resp.content if b.type == "text")


# 料金（2026-11 時点の公表価格, USD / 100万トークン）。コスト表示の目安にのみ使用
PRICES = {"claude-opus-5-5": (4.0, 20.0), "claude-sonnet-5-5": (2.0, 10.0), "claude-haiku-5-5": (0.10, 0.50)}
LAST_USAGE: dict = {}


def _record_usage(model: str, resp) -> None:
    u = getattr(resp, "usage", None)
    if u is None:
        return
    inp, out = getattr(u, "input_tokens", 0) or 0, getattr(u, "output_tokens", 0) or 0
    pin, pout = PRICES.get(model, (float("nan"), float("nan")))
    LAST_USAGE.clear()
    LAST_USAGE.update(input_tokens=inp, output_tokens=out, usd=inp / 1e6 * pin + out / 1e6 * pout)


def _call(client, model: str, effort: str, system: str, content, max_tokens: int, fmt: dict | None):
    kw = dict(model=model, max_tokens=max_tokens, system=system,
              messages=[{"role": "user", "content": content}],
              output_config={"effort": effort, **({"format": fmt} if fmt else {})},
              betas=[FALLBACK_BETA], fallbacks="default")
    try:
        # 入力（PDF など）が大きくなりうるためストリーミングで受け取る
        with client.beta.messages.stream(**kw) as stream:
            resp = stream.get_final_message()
    except TypeError as e:
        if "authentication" not in str(e):
            raise
        raise LLMError("Claude API の認証情報が見つかりません。環境変数 ANTHROPIC_API_KEY を設定してください"
                       "（設定方法は README を参照）") from e
    except anthropic.AuthenticationError as e:
        raise LLMError("Claude API の認証に失敗しました。ANTHROPIC_API_KEY を確認してください") from e
    except anthropic.RateLimitError as e:
        raise LLMError("Claude API のレート制限に達しました。時間をおいて再実行してください") from e
    except anthropic.APIStatusError as e:
        raise LLMError(f"Claude API エラー ({e.status_code}): {e.message}") from e
    except anthropic.APIConnectionError as e:
        raise LLMError("Claude API に接続できませんでした") from e
    _record_usage(model, resp)
    return _text(resp)


def complete_json(client: anthropic.Anthropic, model: str, effort: str, system: str,
                  user, schema: dict, max_tokens: int = 32000) -> dict:
    """構造化出力（JSON スキーマ準拠）で応答を得る。user は文字列またはコンテンツブロックのリスト。"""
    return json.loads(_call(client, model, effort, system, user, max_tokens,
                            {"type": "json_schema", "schema": schema}))


def complete_text(client: anthropic.Anthropic, model: str, effort: str, system: str,
                  user: str, max_tokens: int = 32000) -> str:
    """長めの文章生成。"""
    return _call(client, model, effort, system, user, max_tokens, None)

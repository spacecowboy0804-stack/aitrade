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


def complete_json(client: anthropic.Anthropic, model: str, effort: str, system: str,
                  user: str, schema: dict, max_tokens: int = 16000) -> dict:
    """構造化出力（JSON スキーマ準拠）で応答を得る。"""
    try:
        resp = client.beta.messages.create(
            model=model,
            max_tokens=max_tokens,
            system=system,
            messages=[{"role": "user", "content": user}],
            output_config={"effort": effort, "format": {"type": "json_schema", "schema": schema}},
            betas=[FALLBACK_BETA],
            fallbacks="default",
        )
    except anthropic.AuthenticationError as e:
        raise LLMError("Claude API の認証に失敗しました。ANTHROPIC_API_KEY を確認してください") from e
    except anthropic.RateLimitError as e:
        raise LLMError("Claude API のレート制限に達しました。時間をおいて再実行してください") from e
    except anthropic.APIStatusError as e:
        raise LLMError(f"Claude API エラー ({e.status_code}): {e.message}") from e
    except anthropic.APIConnectionError as e:
        raise LLMError("Claude API に接続できませんでした") from e
    return json.loads(_text(resp))


def complete_text(client: anthropic.Anthropic, model: str, effort: str, system: str,
                  user: str, max_tokens: int = 32000) -> str:
    """長めの文章生成（ストリーミングでタイムアウトを回避）。"""
    try:
        with client.beta.messages.stream(
            model=model,
            max_tokens=max_tokens,
            system=system,
            messages=[{"role": "user", "content": user}],
            output_config={"effort": effort},
            betas=[FALLBACK_BETA],
            fallbacks="default",
        ) as stream:
            resp = stream.get_final_message()
    except anthropic.AuthenticationError as e:
        raise LLMError("Claude API の認証に失敗しました。ANTHROPIC_API_KEY を確認してください") from e
    except anthropic.RateLimitError as e:
        raise LLMError("Claude API のレート制限に達しました。時間をおいて再実行してください") from e
    except anthropic.APIStatusError as e:
        raise LLMError(f"Claude API エラー ({e.status_code}): {e.message}") from e
    except anthropic.APIConnectionError as e:
        raise LLMError("Claude API に接続できませんでした") from e
    return _text(resp)

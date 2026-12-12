# jpstock-ai — AIを活用した日本株 投資情報システム

J-Quants API のデータを使い、**機械学習による銘柄スコアリング**、**Claude による定性分析・日次レポート**、
**ウォークフォワード検証とバックテスト**、**ペーパートレード（仮想売買）**、**Streamlit ダッシュボード**を
一通り備えた投資判断支援システムです。

> ⚠️ 本システムは投資判断の補助を目的としたもので、投資助言ではありません。実際の発注機能はありません。
> バックテストの結果は将来の成果を保証しません。

## リサーチ支援（決算要約・スクリーニング）

実データでの検証で、機械学習スコアに予測力は確認できませんでした（IC 平均 −0.09、t 値 約 −1.4、
バックテストはベンチマークに対し年 −26%）。そのため現在は「値動きの予測」ではなく、
**調べものの手間を減らす道具**を中心にしています。スコア関連のタブは参考として残しています。

### 銘柄スクリーニング

```bash
jpstock -v screen-fetch   # 全上場銘柄の株価（直近 price_days 日）と財務サマリ（直近 lookback_days 営業日分）を取得
jpstock screen            # 指標を計算し、config.toml の [screen] の条件で絞り込み → reports/screen_YYYYMMDD.csv
```

- 指標: 時価総額・予想PER・PBR・実績ROE・予想ROE・自己資本比率・予想配当利回り・予想営業利益率・
  予想純利益成長率・売買代金。定義は `src/jpstock/research/screen.py` の `compute_metrics` を参照。
- ダッシュボードの「スクリーニング」タブで、条件を変えながら絞り込めます。
- 指標が欠けている銘柄は、その条件では**除外**します（判断できないため）。予想EPSが赤字の銘柄は PER を計算しません。
- `screen-fetch` は1日ごとに API を呼ぶため、無料プラン（毎分5回）だと約 105 回で 20〜25 分程度かかる見込みです
  （実測ではありません）。途中で止まっても、再実行すると続きから取得します。
- 無料プランのデータは約12週間遅れです。表示される「株価の日付」を確認してください。

### 決算短信の要約（Claude）

1. 決算短信の PDF（TDnet や各社 IR ページから入手）を `inbox/` フォルダに入れる
2. `jpstock earnings` を実行（ファイルを直接指定することも可: `jpstock earnings path/to/file.pdf`）

- PDF を Claude に送り、業績・前年同期比・通期予想と修正の有無・配当・ポイント・リスク・
  「資料からは分からない点」を、**根拠ページつき**で要約します。数値は資料の記載どおりに転記させ、
  資料に無いことは「記載なし」とするよう指示しています。それでも誤りの可能性はあるため、数値は元資料で確認してください。
- 同じ銘柄の前回の要約があれば、「前回からの変化」も整理します（2回目の呼び出しは要約同士の比較のみで、PDF は再送しません）。
- 同じ PDF は内容で判定して再処理しません（費用の二重払い防止）。結果は `reports/earnings/` とダッシュボードの「決算要約」タブ。
- 実行ごとに、公表単価から計算した費用の目安を表示します（1社あたりの実際の金額は PDF の長さによります。未計測）。
- PDF は 1 ファイル 32MB まで（Claude API の上限）。

## 全体構成

```
 J-Quants API v2 ──┐                         ┌─> ウォークフォワード検証(IC) ─> バックテスト
 (株価/財務/適時開示) ├─> SQLite ─> 特徴量生成 ─┤
 合成データ(sample) ─┘    (data/)   (先読み防止) └─> LightGBM 最新スコア
                                                        │
                                       上位K銘柄 ─> Claude 定性分析（構造化出力・キャッシュ）
                                                        │
                                       総合スコア = MLスコア + 重み × センチメント
                                                        │
                                ┌───────────────────────┼─────────────────────┐
                        ペーパートレード            日次レポート(Claude)      Streamlit
                     (翌営業日寄付で約定)          reports/report_*.md       ダッシュボード
```

| モジュール | 役割 |
|---|---|
| `src/jpstock/data/jquants.py` | J-Quants API v2（`jquants-api-client` の `ClientV2`）から取得 |
| `src/jpstock/data/sample.py` | APIキー無しで試せる合成データ（実在銘柄ではない） |
| `src/jpstock/features.py` | 特徴量（base: テクニカル14+財務5、追加4グループ）、目的変数 |
| `src/jpstock/compare.py` | 特徴量グループの追加効果の比較（有意性つき） |
| `src/jpstock/model.py` | LightGBM、ウォークフォワード学習（パージ付き） |
| `src/jpstock/backtest.py` | 上位N銘柄等金額、取引コスト込みのバックテスト |
| `src/jpstock/llm/` | Claude による定性分析・レポート生成 |
| `src/jpstock/paper.py` | ペーパートレード（単元株・分割・資金不足を考慮） |
| `app/dashboard.py` | Streamlit ダッシュボード |

## セットアップ

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
cp .env.example .env   # JQUANTS_API_KEY / ANTHROPIC_API_KEY を記入
set -a; . ./.env; set +a
```

- **J-Quants**: https://jpx-jquants.com/ で登録し、ダッシュボードで API キーを発行。取得可能な期間・データ種別
  （適時開示 `td/list` など）は契約プランにより異なります。プランで取れない期間は `config.toml` の `start_date` を調整してください。
- **Claude**: `ant auth login`（ブラウザでサインイン）または `ANTHROPIC_API_KEY` を設定。
  未設定の場合、定性分析はスキップされ、レポートはテンプレート版になります。

## 使い方

```bash
# まずは合成データで動作確認（APIキー不要）
.venv/bin/jpstock --provider sample --no-llm fetch
.venv/bin/jpstock --provider sample --no-llm validate
.venv/bin/jpstock --provider sample --no-llm score

# 実データ（合成データは data/jpstock_sample.db・reports/sample/ に分けて保存され、混ざりません）
.venv/bin/jpstock fetch        # データ取得（config.toml の codes、空ならプライム全銘柄）
.venv/bin/jpstock validate     # ウォークフォワード検証 + バックテスト → reports/validation.json
.venv/bin/jpstock score        # 最新スコア + Claude 定性分析 → reports/analyses_*.json
.venv/bin/jpstock report       # 日次レポート → reports/report_*.md
.venv/bin/jpstock compare      # 特徴量グループの追加効果を比較 → reports/feature_compare.json
.venv/bin/jpstock paper rebalance   # 上位銘柄で目標ポートフォリオの注文を予約
.venv/bin/jpstock paper update      # 予約注文を翌営業日の寄付で約定・評価額更新
.venv/bin/jpstock paper status
.venv/bin/jpstock daily        # 日次バッチ: fetch → paper update → score → paper rebalance → report

.venv/bin/streamlit run app/dashboard.py   # ダッシュボード
```

日次の自動実行は `scripts_daily.sh` を cron 等に登録します（例はファイル内コメント参照）。

## 特徴量

| グループ | 内容 | データ（J-Quants） | 利用開始日 |
|---|---|---|---|
| base（常に使用） | 騰落率・ボラティリティ・移動平均乖離・RSI・出来高変化など14種 + ROE・営業利益率・益利回り・純資産利回り・予想増益率 | 株価四本値・財務サマリ | 当日終値／開示の翌営業日 |
| `margin` | 信用買い残の出来高比、信用倍率(対数)、買い残の約4週前比 | 信用取引残高 `/markets/margin-interest` | 公表日の翌営業日（公表日が無い旧週次データは基準日+3営業日を公表日とみなす） |
| `short_sector` | 33業種別の空売り比率（5日平均）とその60日平均からの変化 | 業種別空売り比率 `/markets/short-ratio` | 集計日の翌営業日 |
| `short_pos` | 大口空売り（発行済株式の0.5%以上）の合計比率と報告者数 | 空売り残高報告 `/markets/short-sale-report` | 開示日の翌営業日（最終報告から180日で失効） |
| `sector_rel` | 騰落率・益利回り・純資産利回り・ROE の同業種中央値との差 | 銘柄一覧の33業種 | — |

投資部門別売買状況（`/equities/investor-types`）は市場区分単位の値で、同じ日の全銘柄が同じ値になり銘柄の順位付けに使えないため対象外としました。

### 追加グループの採用手順

追加グループは**既定ではすべて無効**です。材料を増やすと過学習でかえって予測が悪化することがあるためです。

1. `jpstock fetch` で追加データも取得（契約プランで取れないものは警告を出して空のまま続行）
2. `jpstock compare` で、base に各グループを1つずつ足した場合と全部足した場合を比較
3. 判定が「改善（統計的に有意）」のグループだけ `config.toml` の `[features] groups` に追加
4. `jpstock validate` で再検証

有意性は、重なりの無い日付（20営業日おき）の IC 差から t 値を出し、|t|≥2 で判定します。
複数のグループを試すほど偶然「有意」に見えるものが出やすくなるので、判定は参考値として扱ってください。

## 設計上のポイント（バイアス対策）

| 論点 | 対策 |
|---|---|
| 財務データの先読み | 開示日の**翌営業日**から利用（引け後開示を考慮） |
| 約定価格の楽観 | シグナルは当日終値で判定し、**翌営業日寄付**で約定（バックテスト・ペーパー共通） |
| 学習・検証期間の重複 | ウォークフォワードで学習末尾と予測開始の間に `horizon+1` 日の空き（パージ） |
| 過学習 | 浅い木（葉4）、葉の最小サンプル大、学習回数少なめ。特徴量は日次の銘柄間順位に正規化 |
| **LLM の先読み** | Claude は学習時点までの世界知識を持つため、過去日付で分析させると未来を知った評価になる。**定性分析はバックテストに含めず**、ライブ（ペーパートレード）でのみ使用 |
| LLM の幻覚 | 入力データのみに基づくよう指示し、根拠項目 `evidence` と不明点 `unknowns` を必須出力（JSON スキーマで強制） |
| 株式分割 | 収益計算は調整後価格、ペーパーの保有株数は `AdjFactor` で補正 |

## 合成データでの検証結果（参考）

合成データには「ROE が高い銘柄ほど将来リターンがわずかに高い」構造を埋め込んであり、
モデルはこれを最重要特徴量として学習しました（平均 IC 約 0.02〜0.03）。
一方、**ランダムな予測でも 30 銘柄中 5 銘柄・約3年のバックテストでは年率超過リターンが ±10% 程度ばらつきました**。
バックテストの数値だけで有効性を判断せず、IC の安定性やペーパートレードでの実績を合わせて確認してください。
（実データでの性能は未検証です。）

特徴量の比較（合成データ、`jpstock compare`）では、信号を埋め込んだ `margin` が IC +0.026 と最も改善しましたが、
t=+1.35 で「差は不明確」と判定されました。信号を入れていない `short_pos` は IC −0.016 と悪化しています。
また `margin` は IC が改善したのに年率超過リターンは base より低く（+19.5% 対 +24.5%）、
バックテスト1本の数字では材料の良し悪しを判断できないことを示しています。
合成データは信号を意図的に強めにしているため、IC や CAGR の水準そのものに意味はありません。

## 既知の制約

- 配当は考慮していません（トータルリターンを過小評価）
- EPS/BPS は開示時点の株数基準のため、開示後に分割があると次回開示まで PER/PBR 系指標が歪みます
- 取引コストは片道一律 `cost_bps` の近似。マーケットインパクト・値幅制限による約定不能は考慮していません
- 財務の四半期データは累計値のため、ROE は会社予想（通期）を優先して計算しています
- ペーパートレードの注文は成行のみ。ストップ高/安で寄らない場合も始値で約定扱い

## テスト

```bash
.venv/bin/pytest -q
```
Claude 呼び出しはモックで検証しています（API 料金は発生しません）。

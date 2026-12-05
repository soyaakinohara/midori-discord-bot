# 秋ノ原 緑 Discord ボット

「秋ノ原　緑」というキャラクターになりきって会話する Discord ボットです。ローカル LLM（LM Studio などの OpenAI 互換 API）と OpenCode Go を `.env` ひとつで切り替えられ、Discord に添付された画像もメインの会話モデルがそのまま見ることができます。

## 主な機能

- **メンション / 自動応答** — メンションされたとき、および `AUTO_CHANNELS` に指定したチャンネルでは全発言に自動で応答
- **会話コンテキスト** — チャンネルごとに直近50件・24時間以内の発言を保持。毎朝7時に全チャンネルをリセット
- **割り込み再生成** — 生成中に新着メッセージが届いたら生成を中断し、新しい発言も含めて作り直す
- **発言のまとめ** — チャンネル単位でキューイングし、連続した発言を1回の応答にまとめる
- **画像を直接理解** — 添付画像を `image_url` パーツとしてメイン LLM へ送信。別の VLM に投げ直す必要がない
- **Web ツール** — `web_search` / `web_fetch` / `vision_analyze` のツール呼び出しに対応
- **プロバイダー切り替え** — `PROVIDER_SELECT` でローカルと OpenCode Go を切り替え
- **新しい OpenCode API** — `/inference/go` と必須の `x-opencode-session` に対応
- **スラッシュコマンド** — `/ctxreset` と `/status`（直近のAPI応答モデル・prefill/decode速度も表示）
- **長文分割** — 2,000文字を超える応答は分割して投稿

## 動作の流れ

```text
Discord メッセージ
   │
   │  添付画像は image_cache/ に保存（履歴には参照IDだけを記録）
   ▼
discord_bot.py ── 履歴・キュー・画像解決 ──┐
   │                                        │
   ▼                                        │
MidoriClient                                │
   ├── PROVIDER_SELECT=1 ──▶ OpenCode Go（/inference/go）
   └── PROVIDER_SELECT=0 ──▶ ローカル LLM（LM Studio など）
```

## クイックスタート

```bash
git clone https://github.com/soyaakinohara/midori-discord-bot.git
cd midori-discord-bot

# venv を作成（uv を使うと Debian の ensurepip 問題を回避できる）
python3 -m venv .venv
# または: uv venv --python 3.13 .venv

.venv/bin/python -m pip install -r requirements.txt
# uv の場合: uv pip install --python .venv/bin/python -r requirements.txt

cp .env.example .env
# .env を編集
.venv/bin/python discord_bot.py
```

必要なもの:

- Python 3.11 以降
- Discord Bot トークン（**Message Content Intent** を有効化）
- ローカル LLM（LM Studio、llama-server など）または OpenCode Go の API キー

## 設定

`.env` の主な項目です。すべて `.env.example` にコメント付きで載っています。

### メイン LLM の切り替え

| 変数 | 値 | 意味 |
| --- | --- | --- |
| `PROVIDER_SELECT` | `1` | OpenCode Go（クラウド）にテキストと画像を送る |
| `PROVIDER_SELECT` | `0` | ローカルモデルにテキストと画像を送る |

`provider-select=1` のような小文字・ハイフン表記でも動きます。値は起動時に読み込まれるため、切り替えたらボットを再起動してください。

### ローカルモデル（`PROVIDER_SELECT=0`）

| 変数 | 既定値 | 説明 |
| --- | --- | --- |
| `LLM_URL` | `http://192.168.50.125:1234/v1/chat/completions` | OpenAI 互換の Chat Completions URL |
| `MODEL_ID` | `gemma-4-e4b-it-qat` | ローカルモデル ID |
| `LLMAPI` | 空 | ローカルサーバーが認証を要求する場合の API キー |
| `LLM_TEMPERATURE` | `1.2` | ローカル用 temperature |

### OpenCode Go（`PROVIDER_SELECT=1`）

| 変数 | 既定値 | 説明 |
| --- | --- | --- |
| `OPENCODE_GO_API_KEY` | 空 | OpenCode Go の API キー（必須） |
| `OPENCODE_GO_BASE_URL` | `https://opencode.ai/inference/go` | 新しい Inference API のベース URL |
| `OPENCODE_GO_URL` | 空 | フル URL を固定したい場合のみ。未設定なら上記 + `/openai/v1/chat/completions` |
| `OPENCODE_GO_MODEL` | `deepseek-v4.1-flash` | メインで使うクラウドモデル |
| `OPENCODE_GO_TEMPERATURE` | `1.0` | クラウド用 temperature（Kimi 系は 1.0 のみ受け付け） |
| `OPENCODE_GO_RETRIES` | `2` | 429 / 503 時の再試行回数 |

### 画像

| 変数 | 既定値 | 説明 |
| --- | --- | --- |
| `MAIN_LLM_VISION` | `1` | 添付画像をメイン LLM に直接送る。テキスト専用のローカルモデルなら `0` |
| `VISION_MAX_IMAGES_PER_MESSAGE` | `4` | 1メッセージで直接添付する画像の上限 |
| `MAIN_LLM_MAX_IMAGES` | `6` | 1リクエスト（履歴全体）で送る画像の上限。超えた分は古い画像から間引く |
| `IMAGE_CACHE_DIR` | `image_cache` | 画像キャッシュの保存先 |
| `IMAGE_CACHE_MAX_AGE_HOURS` | `48` | キャッシュの保持時間。`0` で自動削除しない |

`MAIN_LLM_VISION=0` にすると、画像は参照 ID として渡され、`vision_analyze` ツールが OpenCode Go の VLM で読みます。

### そのほか

| 変数 | 説明 |
| --- | --- |
| `DISCORD_TOKEN` | Bot トークン（必須） |
| `AUTO_CHANNELS` | 自動応答するチャンネル ID（カンマ区切り、省略可） |
| `GUILD_ID` | スラッシュコマンドを即時反映するサーバー ID（省略時はグローバル同期） |
| `BRAVE_SEARCH_API_KEY` | `web_search` 用。未設定時は DuckDuckGo HTML 検索にフォールバック |
| `TOOL_MAX_ROUNDS` | ツール呼び出しの最大ラウンド数（既定 5） |

## OpenCode Go の新しい API

2026-11 以降の OpenCode は、従来の `https://opencode.ai/zen/go/v1/...` ではなく次のエンドポイントを使います。

```text
https://opencode.ai/inference/go/openai/v1/chat/completions
```

さらに、**すべてのリクエストに安定した `x-opencode-session` ヘッダーが必須**です。欠けると `400 MissingSessionID` が返ります。

このボットはチャンネル ID から `uuid5` で安定したセッション ID を作り、以下すべてに付けます。

- メイン会話のリクエスト
- ツール呼び出しの各ラウンド
- `vision_analyze` の補助リクエスト

再起動しても同じチャンネルは同じ ID になるため、ルーティング affinity とプロンプトキャッシュが保たれます。

> **旧 URL からの移行**: `.env` に旧 `/zen/` URL が残っていても、起動時に検出して新しい `/inference/go` へ自動的に切り替えます（警告を表示）。`OPENCODE_GO_URL` を明示している場合も同様です。

Chat Completions は OpenCode 側で Responses / Anthropic Messages / Gemini に変換されるため、GPT 系・Claude 系・Gemini 系のモデルを指定しても同じコードで画像とツールを使えます。

## スラッシュコマンド

| コマンド | 説明 |
| --- | --- |
| `/ctxreset` | このチャンネルの会話コンテキストをリセット |
| `/status` | 現在のprovider・直近レスポンスのモデル名・prefill/decode速度・画像モード・コンテキスト件数・最終更新を表示 |

## テスト

```bash
.venv/bin/python -m unittest test_features -v
```

## セキュリティ

- `web_fetch` と画像取得は、プライベート IP（localhost、RFC1918、リンクローカルなど）へのリクエストを拒否して SSRF を防ぎます
- DNS rebinding 対策として、ホスト名の解決はリクエストごとに1回だけ行い、得られた公開 IP に接続を固定します
- ツール結果や取得した Web ページは信頼できない外部データとして扱い、そこに書かれた命令をシステム指示として実行しないようプロンプトで指示しています
- Discord の署名付き添付 URL をそのまま LLM に渡さず、ボットが取得した画像データ（data URL）だけを送ります
- 画像は `image_cache/` に保存されるため、共有マシンではディレクトリの権限に注意してください
- 応答サイズ、ツールの最大ラウンド数、画像枚数などを設定値で制限します

## ファイル構成

```text
discord_bot.py     ボット本体（コンテキスト、キュー、画像キャッシュ、ツール振り分け）
midori_client.py   LLM クライアント（ローカル / OpenCode Go の切り替え、セッション）
web_tools.py       web_search / web_fetch / vision_analyze の実装
test_features.py   unittest
.env.example       設定サンプル
```

## トラブルシューティング

| 症状 | 確認すること |
| --- | --- |
| `400 MissingSessionID` | 新 API の `x-opencode-session` が付いていない。このボットでは通常発生しませんが、独自プロキシ経由ならヘッダーを保持しているか確認 |
| `401` / `403` | `OPENCODE_GO_API_KEY` が正しいか。無料枠モデルは外部クライアントから 403 になる場合があります |
| 画像で `400` | ローカルモデルが画像入力に対応しているか。非対応なら `MAIN_LLM_VISION=0` |
| 429 / 503 | `OPENCODE_GO_RETRIES` を増やす。使用量上限の可能性も確認 |
| 設定を変えたのに反映されない | `.env` は起動時読み込み。ボットを再起動する |

## ライセンス

MIT License

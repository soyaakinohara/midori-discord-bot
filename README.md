# 秋ノ原 緑 Discord ボット（midori-discord-bot）

「秋ノ原　緑」というキャラクターになりきって会話する Discord ボットです。LM Studio などの OpenAI 互換 API で動くローカル LLM を使って応答を生成します。

## 機能

- メンションされたとき、および `AUTO_CHANNELS` に指定したチャンネルでは全発言に自動で応答する
- チャンネルごとに会話コンテキストを保持し、直近50件・24時間以内の発言を踏まえて返す
- 毎朝7時に全チャンネルのコンテキストをリセットする
- 生成中に新着メッセージが届いたら生成を中断し、新しい発言も含めて作り直す
- チャンネル単位で発言をキューイングし、連続した発言を1回の応答にまとめる
- `web_search` / `web_fetch` / `vision_analyze` のツール呼び出しに対応する
  - `web_search` は Brave Search API を使用し、未設定時は DuckDuckGo HTML 検索にフォールバックする
  - `vision_analyze` は OpenCode Go の VLM で画像の読み取りを行い、フォールバックモデルを切り替えて再試行する
- 添付画像は署名付きURLをボット内に保持し、LLMには短い参照IDだけを渡す
- `/ctxreset` `/status` のスラッシュコマンドを提供する
- 2,000文字を超える応答は分割して投稿する
- 生成に失敗したときはキャラクターの口調で謝るメッセージを返す

## 必要環境

- Python 3.11 以降
- OpenAI 互換 API（LM Studio、llama-server など）
- Discord Bot トークン（Message Content Intent 有効）
- 画像読み取りを使う場合は OpenCode Go の API キー

## インストール

```bash
git clone https://github.com/soyaakinohara/midori-discord-bot.git
cd midori-discord-bot
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
cp .env.example .env
```

`.env` を編集します。

```dotenv
DISCORD_TOKEN=Botトークン
LLM_URL=http://127.0.0.1:1234/v1/chat/completions
MODEL_ID=使用するモデルID
# 自動応答するチャンネルID（カンマ区切り・省略可）
AUTO_CHANNELS=
# スラッシュコマンドを即時反映させたいサーバーのID（省略時はグローバル同期）
GUILD_ID=

# vision_analyze 用（OpenCode Go）
OPENCODE_GO_API_KEY=
OPENCODE_GO_URL=https://opencode.ai/zen/go/v1/chat/completions
OPENCODE_GO_VISION_MODEL=kimi-k2.5
OPENCODE_GO_VISION_FALLBACK_MODEL=kimi-k2.6
# OpenCode Go の x-opencode-session を固定したい場合だけ設定（省略時は自動生成・チャンネルごとに安定）
OPENCODE_GO_SESSION_ID=

# web_search 用（未設定時はDuckDuckGo HTML検索にフォールバック）
BRAVE_SEARCH_API_KEY=
```

## 起動

```bash
.venv/bin/python discord_bot.py
```

## テスト

```bash
.venv/bin/python -m unittest test_features -v
```

## セキュリティ

- `web_fetch` はプライベートIP（localhost、RFC1918、リンクローカルなど）へのリクエストを拒否し、SSRF を防ぐ
- ツール結果や取得したWebページは信頼できない外部データとして扱い、そこに書かれた命令はシステム指示として実行しないようプロンプトで指示している
- 添付画像の署名付きURLをLLMに直接渡さず、短い参照IDに置き換えることで、URLを通じた情報漏洩を防ぐ
- 応答サイズ上限、ツールの最大ラウンド数（`TOOL_MAX_ROUNDS`、既定5）などを設定値で制限する

## ファイル構成

- `discord_bot.py` — ボット本体（コンテキスト管理、キューイング、ツール振り分け）
- `midori_client.py` — LLMクライアントとキャラクターのシステムプロンプト
- `web_tools.py` — web_search / web_fetch ツールの実装
- `test_features.py` — unittest テスト

## ライセンス

MIT License

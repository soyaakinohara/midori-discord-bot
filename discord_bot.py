import os
import json
import re
import asyncio
import logging
import threading
import uuid
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from typing import List, Dict, Any, Optional
from urllib.parse import urlparse

import discord
from discord.ext import commands
from apscheduler.schedulers.asyncio import AsyncIOScheduler

from midori_client import GenerationCancelled, MidoriClient, SYSTEM_PROMPT, TOOL_SYSTEM_PROMPT
from web_tools import WebTools, tool_definitions

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-8s %(name)s %(message)s"
)
logger = logging.getLogger("midori-discord")

CONTEXT_FILE = "discord_contexts.json"
MAX_CONTEXT_MESSAGES = 50
MAX_CONTEXT_AGE_HOURS = 24


def load_contexts() -> Dict[str, Any]:
    if not os.path.exists(CONTEXT_FILE):
        return {}
    try:
        with open(CONTEXT_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
            # 古いものを削除
            now = datetime.now(timezone.utc)
            cleaned = {}
            for channel_id, ctx in data.items():
                updated = ctx.get("last_updated")
                if updated:
                    updated_dt = datetime.fromisoformat(updated)
                    if now - updated_dt < timedelta(hours=MAX_CONTEXT_AGE_HOURS):
                        cleaned[channel_id] = ctx
            return cleaned
    except Exception as e:
        logger.error(f"コンテキスト読み込みエラー: {e}")
        return {}


def save_contexts(contexts: Dict[str, Any]):
    try:
        with open(CONTEXT_FILE, "w", encoding="utf-8") as f:
            json.dump(contexts, f, ensure_ascii=False, indent=2)
    except Exception as e:
        logger.error(f"コンテキスト保存エラー: {e}")


class MidoriDiscordBot(commands.Bot):
    def __init__(self):
        intents = discord.Intents.default()
        intents.message_content = True
        intents.guilds = True
        intents.messages = True

        super().__init__(command_prefix="!", intents=intents, help_command=None)

        self.midori = MidoriClient()
        self.web_tools = WebTools(self.midori.env)
        self.contexts: Dict[str, Any] = load_contexts()
        self.attachment_refs: Dict[str, Dict[str, str]] = {
            channel_id: {
                str(ref): str(url)
                for ref, url in (ctx.get("attachments", {}) or {}).items()
                if url
            }
            for channel_id, ctx in self.contexts.items()
        }
        self.scheduler = AsyncIOScheduler()
        self._synced = False
        self.pending_prompts: Dict[str, List[str]] = defaultdict(list)
        self.channel_workers: Dict[str, asyncio.Task] = {}
        self.active_cancellations: Dict[str, threading.Event] = {}

        try:
            self.tool_max_rounds = max(1, min(int(self.midori.env.get("TOOL_MAX_ROUNDS", "5")), 10))
        except ValueError:
            self.tool_max_rounds = 5

        auto_channels_str = self.midori.env.get("AUTO_CHANNELS", "")
        self.auto_channels = set()
        for c in auto_channels_str.split(","):
            cid = self._parse_channel_id(c)
            if cid:
                self.auto_channels.add(cid)
            elif c.strip():
                logger.warning(f"無効なチャンネル指定をスキップ: {c.strip()}")

    async def setup_hook(self):
        # 毎朝7時に全コンテキストリセット
        self.scheduler.add_job(self.reset_all_contexts, "cron", hour=7, minute=0, id="daily_reset")
        self.scheduler.start()
        logger.info("[Scheduler] 毎朝7時のコンテキストリセットを登録")

        # スラッシュコマンドを登録
        @self.tree.command(name="ctxreset", description="このチャンネルの会話コンテキストをリセットします")
        async def ctxreset_cmd(interaction: discord.Interaction):
            self.reset_channel(self._channel_key(interaction.channel))
            await interaction.response.send_message("🔄 このチャンネルのコンテキストをリセットしました。")

        @self.tree.command(name="status", description="現在のコンテキスト状態を確認します")
        async def status_cmd(interaction: discord.Interaction):
            channel_id = self._channel_key(interaction.channel)
            ctx_data = self.contexts.get(channel_id)
            if not ctx_data:
                await interaction.response.send_message("📭 このチャンネルにはまだコンテキストがありません。")
                return
            messages = ctx_data.get("messages", [])
            updated = ctx_data.get("last_updated", "不明")
            await interaction.response.send_message(f"📝 コンテキストメッセージ数: {len(messages)}件\n🕒 最終更新: {updated}")

    async def on_ready(self):
        logger.info(f"✅ 起動: {self.user} | Guilds: {len(self.guilds)}")
        logger.info(f"🤖 自動応答チャンネル: {self.auto_channels}")

        if self._synced:
            return
        try:
            before = self.tree.get_commands()
            logger.info(f"スラッシュコマンド登録前: {len(before)} 個")
            guild_id_str = self.midori.env.get("GUILD_ID", "").strip()
            if guild_id_str:
                guild = discord.Object(id=int(guild_id_str))
                synced = await self.tree.sync(guild=guild)
                logger.info(f"スラッシュコマンド同期完了（ギルド {guild_id_str}）: {len(synced)} 個")
            else:
                synced = await self.tree.sync()
                logger.info(f"スラッシュコマンド同期完了（グローバル）: {len(synced)} 個")
            self._synced = True
        except Exception as e:
            logger.error(f"スラッシュコマンド同期エラー: {e}")

    async def reset_all_contexts(self):
        for cancel_event in self.active_cancellations.values():
            cancel_event.set()
        self.pending_prompts.clear()
        self.contexts.clear()
        self.attachment_refs.clear()
        save_contexts(self.contexts)
        logger.info("🔄 全チャンネルのコンテキストをリセットしました")

    @staticmethod
    def _parse_channel_id(text: str) -> Optional[int]:
        """チャンネルIDまたはDiscord URLから数値IDを抽出"""
        text = text.strip()
        if not text:
            return None
        if "/" in text:
            m = re.search(r"/(\d+)$", text)
            if m:
                return int(m.group(1))
            return None
        try:
            return int(text)
        except ValueError:
            return None

    def _channel_key(self, channel) -> str:
        return str(channel.id)

    def _trim_context(self, messages: List[Dict[str, str]]) -> List[Dict[str, str]]:
        # システムプロンプト + 直近MAX_CONTEXT_MESSAGES件
        return messages[-MAX_CONTEXT_MESSAGES:]

    def get_messages(self, channel_id: str) -> List[Dict[str, str]]:
        ctx = self.contexts.get(channel_id)
        if not ctx:
            return []
        # 24時間以上古い場合はリセット
        updated = ctx.get("last_updated")
        if updated:
            updated_dt = datetime.fromisoformat(updated)
            if datetime.now(timezone.utc) - updated_dt >= timedelta(hours=MAX_CONTEXT_AGE_HOURS):
                self.contexts.pop(channel_id, None)
                save_contexts(self.contexts)
                return []
        return ctx.get("messages", [])

    def add_exchange(self, channel_id: str, user_text: str, assistant_text: str):
        if channel_id not in self.contexts:
            self.contexts[channel_id] = {
                "messages": [],
                "last_updated": datetime.now(timezone.utc).isoformat(),
                "attachments": self.attachment_refs.get(channel_id, {}),
            }

        messages = self.contexts[channel_id]["messages"]
        messages.append({"role": "user", "content": user_text})
        messages.append({"role": "assistant", "content": assistant_text})
        messages = self._trim_context(messages)

        self.contexts[channel_id]["messages"] = messages
        self.contexts[channel_id]["attachments"] = self.attachment_refs.get(channel_id, {})
        self.contexts[channel_id]["last_updated"] = datetime.now(timezone.utc).isoformat()
        save_contexts(self.contexts)

    def reset_channel(self, channel_id: str):
        active = self.active_cancellations.get(channel_id)
        if active:
            active.set()
        self.pending_prompts.pop(channel_id, None)
        self.contexts.pop(channel_id, None)
        self.attachment_refs.pop(channel_id, None)
        save_contexts(self.contexts)

    @staticmethod
    def _combine_pending_prompts(prompts: List[str]) -> str:
        """短時間に届いた複数の発言を、順序を保った再考用プロンプトにまとめる。"""
        if len(prompts) == 1:
            return prompts[0]
        return "\n\n".join(
            f"[途中で届いたメッセージ {index}]\n{prompt}"
            for index, prompt in enumerate(prompts, start=1)
        )

    def _requeue_prompts(self, channel_id: str, prompts: List[str]):
        """キャンセルされたバッチを、新着メッセージより前に戻す。"""
        self.pending_prompts[channel_id] = prompts + self.pending_prompts.get(channel_id, [])

    def _enqueue_prompt(self, channel_id: str, channel, prompt: str):
        """発言をキューに追加し、実行中なら再考を要求する。"""
        active = self.active_cancellations.get(channel_id)
        if active:
            active.set()

        self.pending_prompts[channel_id].append(prompt)
        worker = self.channel_workers.get(channel_id)
        if worker is None or worker.done():
            self.channel_workers[channel_id] = asyncio.create_task(
                self._process_channel_queue(channel_id, channel)
            )

    async def _process_channel_queue(self, channel_id: str, channel):
        """チャンネル単位で発言をまとめて生成し、新着時は古い生成を破棄する。"""
        current_task = asyncio.current_task()
        try:
            while self.pending_prompts.get(channel_id):
                prompts = self.pending_prompts.pop(channel_id)
                cancel_event = threading.Event()
                self.active_cancellations[channel_id] = cancel_event
                combined_prompt = self._combine_pending_prompts(prompts)
                try:
                    async with channel.typing():
                        response = await self.generate_response(
                            channel_id,
                            combined_prompt,
                            should_cancel=cancel_event.is_set,
                        )

                    if cancel_event.is_set():
                        self._requeue_prompts(channel_id, prompts)
                        continue

                    if response:
                        self.add_exchange(channel_id, combined_prompt, response)
                        await self._send_response(channel, response)
                except GenerationCancelled:
                    self._requeue_prompts(channel_id, prompts)
                except Exception as exc:
                    if cancel_event.is_set():
                        self._requeue_prompts(channel_id, prompts)
                    else:
                        logger.error("チャンネル処理エラー: %s", exc)
                finally:
                    if self.active_cancellations.get(channel_id) is cancel_event:
                        self.active_cancellations.pop(channel_id, None)
        finally:
            if self.channel_workers.get(channel_id) is current_task:
                self.channel_workers.pop(channel_id, None)

    @staticmethod
    def _attachment_ref(attachment: discord.Attachment, index: int) -> str:
        attachment_id = getattr(attachment, "id", None)
        return f"discord_attachment:{attachment_id or index}"

    @staticmethod
    def _attachment_url(attachment: discord.Attachment) -> str:
        """画像CDNの一時URLより、DiscordのプロキシURLを優先する。"""
        return getattr(attachment, "proxy_url", None) or attachment.url

    def _register_attachments(self, channel_id: str, message: discord.Message):
        """添付URLをボット内に保持し、LLMには短い参照IDだけを見せる。"""
        if not message.attachments:
            return

        refs = self.attachment_refs.setdefault(channel_id, {})
        for index, attachment in enumerate(message.attachments):
            refs[self._attachment_ref(attachment, index)] = self._attachment_url(attachment)

        if channel_id not in self.contexts:
            self.contexts[channel_id] = {
                "messages": [],
                "last_updated": datetime.now(timezone.utc).isoformat(),
            }
        self.contexts[channel_id]["attachments"] = refs
        save_contexts(self.contexts)

    def _build_user_prompt(self, message: discord.Message) -> str:
        """送信者を明示した、LLMに渡すDiscordメッセージを作る。"""
        author = message.author
        display_name = getattr(author, "display_name", str(author))
        username = getattr(author, "name", str(author))
        author_id = getattr(author, "id", "unknown")
        guild_name = getattr(message.guild, "name", None) or "ダイレクトメッセージ"

        content = message.content or "(テキストなし)"
        if self.user:
            content = content.replace(f"<@{self.user.id}>", "")
            content = content.replace(f"<@!{self.user.id}>", "").strip() or "(テキストなし)"

        lines = [
            "[Discordユーザーメッセージ]",
            f"送信者表示名: {display_name}",
            f"Discordユーザー名: {username}",
            f"DiscordユーザーID: {author_id}",
            f"サーバー/場所: {guild_name}",
            f"チャンネルID: {message.channel.id}",
            f"本文: {content}",
        ]
        if message.attachments:
            lines.append("添付ファイル:")
            for index, attachment in enumerate(message.attachments):
                content_type = attachment.content_type or "不明"
                lines.append(
                    f"- 画像参照ID={self._attachment_ref(attachment, index)}; "
                    f"ファイル名={attachment.filename}; 種類={content_type}"
                )
            lines.append(
                "画像について質問された場合は、画像参照IDを vision_analyze の image_url に渡してください。"
            )
        return "\n".join(lines)

    def _resolve_attachment_url(self, channel_id: str, image_url: str) -> str:
        """参照ID、または変形されたDiscord CDN URLを元の署名付きURLへ戻す。"""
        candidate = image_url.strip()
        refs = self.attachment_refs.get(channel_id, {})
        if candidate in refs:
            return refs[candidate]

        parsed = urlparse(candidate)
        if parsed.hostname in {"cdn.discordapp.com", "media.discordapp.net"}:
            for original_url in refs.values():
                if urlparse(original_url).path == parsed.path:
                    return original_url
        return candidate

    @staticmethod
    def _opencode_session_id(channel_id: Optional[str] = None) -> Optional[str]:
        """OpenCode Go の x-opencode-session 用にチャンネルごとの安定IDを作る。
        再起動しても同じチャンネルは同じIDになり、ルーティング affinity が保たれる。"""
        if not channel_id:
            return None
        return str(uuid.uuid5(uuid.NAMESPACE_URL, f"midori-discord-bot:{channel_id}"))

    def _dispatch_tool(self, name: str, arguments: Dict[str, Any], channel_id: Optional[str] = None) -> str:
        """LLMのtool_callを許可されたローカルツールへ振り分ける。"""
        if name in {"web_search", "web_fetch"}:
            return self.web_tools.run(name, arguments)

        if name == "vision_analyze":
            try:
                image_url = str(arguments.get("image_url", "")).strip()
                question = str(arguments.get("question", "")).strip()
                model = arguments.get("model")
                image_data_url = self.web_tools.fetch_image_as_data_url(image_url)
                result = self.midori.vision_analyze(
                    image_data_url,
                    question,
                    model=model,
                    session_id=self._opencode_session_id(channel_id),
                )
                return json.dumps(
                    {"result": result[:12000], "model": model or self.midori.opencode_go_vision_model},
                    ensure_ascii=False,
                )
            except Exception as exc:
                logger.warning("vision_analyze エラー: %s", exc)
                return json.dumps({"error": str(exc)}, ensure_ascii=False)

        return json.dumps({"error": f"未対応のツールです: {name}"}, ensure_ascii=False)

    async def generate_response(
        self,
        channel_id: str,
        user_text: str,
        should_cancel=None,
    ) -> str:
        history = self.get_messages(channel_id)
        messages = [{"role": "system", "content": SYSTEM_PROMPT + TOOL_SYSTEM_PROMPT}]
        messages.extend(history)
        messages.append({"role": "user", "content": user_text})

        def dispatch_tool(name: str, arguments: Dict[str, Any]) -> str:
            resolved_arguments = dict(arguments)
            if name == "vision_analyze":
                resolved_arguments["image_url"] = self._resolve_attachment_url(
                    channel_id,
                    str(resolved_arguments.get("image_url", "")),
                )
            return self._dispatch_tool(name, resolved_arguments, channel_id=channel_id)

        loop = asyncio.get_running_loop()
        try:
            response = await loop.run_in_executor(
                None,
                lambda: self.midori.chat_with_tools(
                    messages,
                    tool_definitions(),
                    dispatch_tool,
                    temperature=1.2,
                    max_tokens=20000,
                    max_rounds=self.tool_max_rounds,
                    should_cancel=should_cancel,
                )
            )
        except GenerationCancelled:
            raise
        except Exception as e:
            logger.error(f"LLM生成エラー: {e}")
            return "うまく考えられなかったみたい。もう一度話しかけてくれる？"

        if response:
            return response.strip()
        return "うまく考えられなかったみたい。もう一度話しかけてくれる？"

    async def _send_response(self, channel, response: str):
        try:
            for chunk in self._split_discord_message(response):
                await channel.send(chunk)
        except Exception as exc:
            logger.error(f"Discord送信エラー: {exc}")

    async def on_message(self, message: discord.Message):
        if message.author.bot:
            return

        await self.process_commands(message)

        channel_id = self._channel_key(message.channel)
        is_auto = message.channel.id in self.auto_channels
        is_mentioned = self.user in message.mentions

        if not is_auto and not is_mentioned:
            return

        self._register_attachments(channel_id, message)
        user_prompt = self._build_user_prompt(message)
        self._enqueue_prompt(channel_id, message.channel, user_prompt)

    @staticmethod
    def _split_discord_message(text: str, max_length: int = 1900) -> List[str]:
        """Discordの2000文字制限を超える応答を分割する。"""
        text = text.strip()
        if not text:
            return []
        return [text[start:start + max_length] for start in range(0, len(text), max_length)]



def main():
    token = os.getenv("DISCORD_TOKEN") or MidoriClient().env.get("DISCORD_TOKEN")
    if not token:
        raise RuntimeError("DISCORD_TOKEN が .env に設定されていません")

    bot = MidoriDiscordBot()
    bot.run(token)


if __name__ == "__main__":
    main()

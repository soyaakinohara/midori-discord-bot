import os
import json
import re
import math
import asyncio
import logging
import threading
import time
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
DEFAULT_IMAGE_CACHE_DIR = "image_cache"
# 履歴には実画像ではなく、このスキームの参照だけを保存する。
IMAGE_REF_SCHEME = "attachment://"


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
        # 画像をメインLLMへ直接 image_url パーツとして送るか。
        # テキスト専用のローカルモデルを使うときは MAIN_LLM_VISION=0 にする。
        self.main_llm_vision = self.midori.env_flag("MAIN_LLM_VISION", default=True)
        self.max_images_per_message = self.midori.env_int(
            "VISION_MAX_IMAGES_PER_MESSAGE", 4, 0, 8
        )
        # 1リクエスト（履歴全体）で送る画像の上限。古い画像から間引く。
        self.max_images_per_request = self.midori.env_int(
            "MAIN_LLM_MAX_IMAGES", 6, 0, 16
        )
        self.image_cache_dir = self.midori.env_get(
            "IMAGE_CACHE_DIR", DEFAULT_IMAGE_CACHE_DIR
        ).strip() or DEFAULT_IMAGE_CACHE_DIR
        try:
            os.makedirs(self.image_cache_dir, exist_ok=True)
        except OSError as exc:
            logger.warning("画像キャッシュディレクトリを作成できません: %s", exc)
        self._prune_image_cache()
        self.scheduler = AsyncIOScheduler()

        self._synced = False
        self.pending_prompts: Dict[str, List[Any]] = defaultdict(list)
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

    @staticmethod
    def _format_rate(timings: Any, key: str) -> str:
        """Chat Completions の timing 値を /status 用に整形する。"""
        if not isinstance(timings, dict):
            return "未取得"
        value = timings.get(key)
        if value is None:
            return "未取得"
        try:
            rate = float(value)
        except (TypeError, ValueError):
            return "未取得"
        if not math.isfinite(rate) or rate < 0:
            return "未取得"
        return f"{rate:.1f} tok/s"

    def _format_status(self, channel_id: str) -> str:
        """直近のAPI応答モデルとprefill/decode速度を含む状態表示を作る。"""
        provider = "OpenCode Go" if self.midori.provider_select else "ローカル"
        image_mode = (
            "メインLLMへ直接添付" if self.main_llm_vision else "参照ID + vision_analyze"
        )
        last_stats = getattr(self.midori, "last_request_stats", None)
        if isinstance(last_stats, dict):
            returned_model = last_stats.get("model")
            timings = last_stats.get("timings")
        else:
            returned_model = None
            timings = None
        model_name = str(returned_model) if returned_model else "まだ取得なし"
        prefill = self._format_rate(timings, "prompt_per_second")
        decode = self._format_rate(timings, "predicted_per_second")
        header = (
            f"🧠 メインLLM: {provider}\n"
            f"📦 直近応答モデル: {model_name}\n"
            f"⚡ Prefill: {prefill} | Decode: {decode}\n"
            f"🖼 画像: {image_mode}"
        )

        ctx_data = self.contexts.get(channel_id)
        if not ctx_data:
            return f"{header}\n📭 このチャンネルにはまだコンテキストがありません。"
        messages = ctx_data.get("messages", [])
        updated = ctx_data.get("last_updated", "不明")
        return (
            f"{header}\n📝 コンテキストメッセージ数: {len(messages)}件"
            f"\n🕒 最終更新: {updated}"
        )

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
            await interaction.response.send_message(self._format_status(channel_id))

    async def on_ready(self):
        logger.info(f"✅ 起動: {self.user} | Guilds: {len(self.guilds)}")
        logger.info(f"🤖 自動応答チャンネル: {self.auto_channels}")
        logger.info(
            "🧠 メインLLM: %s (%s) | 画像の直接添付: %s",
            self.midori.active_provider,
            self.midori.active_model,
            "有効" if self.main_llm_vision else "無効",
        )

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
        self._prune_image_cache()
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

    def _trim_context(self, messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        # システムプロンプト + 直近MAX_CONTEXT_MESSAGES件
        return messages[-MAX_CONTEXT_MESSAGES:]

    def get_messages(self, channel_id: str) -> List[Dict[str, Any]]:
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

    def add_exchange(self, channel_id: str, prompt: Any, assistant_text: str):
        """ユーザーメッセージと応答を履歴に保存する。

        prompt は {"text": ..., "images": [...]} か、従来どおりの文字列。
        画像は base64 ではなく参照IDだけを保存し、リクエスト時に実データへ解決する。
        """
        if channel_id not in self.contexts:
            self.contexts[channel_id] = {
                "messages": [],
                "last_updated": datetime.now(timezone.utc).isoformat(),
                "attachments": self.attachment_refs.get(channel_id, {}),
            }

        prompt_text, image_refs = self._normalize_prompt(prompt)
        messages = self.contexts[channel_id]["messages"]
        messages.append(
            {"role": "user", "content": self._build_user_content(prompt_text, image_refs)}
        )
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
    def _normalize_prompt(prompt: Any) -> tuple[str, List[str]]:
        """文字列 / プロンプトdict のどちらも (text, image_refs) に正規化する。"""
        if isinstance(prompt, dict):
            text = str(prompt.get("text", ""))
            images = prompt.get("images") or []
            return text, [str(ref) for ref in images if ref]
        return str(prompt), []

    @staticmethod
    def _combine_pending_prompts(prompts: List[Any]) -> Dict[str, Any]:
        """短時間に届いた複数の発言を、順序を保った再考用プロンプトにまとめる。"""
        normalized = [MidoriDiscordBot._normalize_prompt(prompt) for prompt in prompts]
        if len(normalized) == 1:
            text, images = normalized[0]
            return {"text": text, "images": images}

        combined_text = "\n\n".join(
            f"[途中で届いたメッセージ {index}]\n{text}"
            for index, (text, _images) in enumerate(normalized, start=1)
        )
        images: List[str] = []
        for _text, refs in normalized:
            for ref in refs:
                if ref not in images:
                    images.append(ref)
        return {"text": combined_text, "images": images}

    def _requeue_prompts(self, channel_id: str, prompts: List[Any]):
        """キャンセルされたバッチを、新着メッセージより前に戻す。"""
        self.pending_prompts[channel_id] = prompts + self.pending_prompts.get(channel_id, [])

    def _enqueue_prompt(self, channel_id: str, channel, prompt: Any):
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

    def _image_cache_path(self, ref: str) -> str:
        """参照IDから画像キャッシュのファイルパスを作る。"""
        safe_id = re.sub(r"[^A-Za-z0-9_.-]", "_", ref.split(":", 1)[-1])
        return os.path.join(self.image_cache_dir, f"{safe_id}.dataurl")

    def _prune_image_cache(self) -> None:
        """古い画像キャッシュを削除する（既定48時間、0で無効）。"""
        max_age_hours = self.midori.env_int("IMAGE_CACHE_MAX_AGE_HOURS", 48, 0, 720)
        if max_age_hours <= 0:
            return
        cutoff = time.time() - max_age_hours * 3600
        removed = 0
        try:
            entries = os.scandir(self.image_cache_dir)
        except OSError:
            return
        with entries:
            for entry in entries:
                if not entry.name.endswith(".dataurl"):
                    continue
                try:
                    if entry.is_file() and entry.stat().st_mtime < cutoff:
                        os.remove(entry.path)
                        removed += 1
                except OSError:
                    continue
        if removed:
            logger.info("🧹 古い画像キャッシュを削除: %s件", removed)

    def _cache_attachment_image(self, attachment: discord.Attachment, ref: str) -> bool:
        """添付画像をSSRF対策済みの取得経路でダウンロードし、data URLとして保存する。"""
        path = self._image_cache_path(ref)
        if os.path.exists(path):
            return True
        data_url = self.web_tools.fetch_image_as_data_url(
            self._attachment_url(attachment)
        )
        if not data_url.startswith("data:image/"):
            return False
        try:
            os.makedirs(self.image_cache_dir, exist_ok=True)
            tmp_path = f"{path}.tmp"
            with open(tmp_path, "w", encoding="ascii") as f:
                f.write(data_url)
            os.replace(tmp_path, path)
        except OSError as exc:
            logger.warning("画像キャッシュの保存に失敗: %s", exc)
            return False
        return True

    def _resolve_image_ref(self, channel_id: str, ref: str) -> Optional[str]:
        """参照IDを data URL に解決する。キャッシュが無ければ元URLから再取得する。"""
        path = self._image_cache_path(ref)
        if os.path.exists(path):
            try:
                with open(path, "r", encoding="ascii") as f:
                    data_url = f.read().strip()
                if data_url.startswith("data:image/"):
                    return data_url
            except OSError as exc:
                logger.warning("画像キャッシュの読み込みに失敗: %s", exc)
            try:
                os.remove(path)
            except OSError:
                pass

        original_url = self.attachment_refs.get(channel_id, {}).get(ref)
        if not original_url:
            return None
        try:
            data_url = self.web_tools.fetch_image_as_data_url(original_url)
        except Exception as exc:
            logger.warning("画像の再取得に失敗 (%s): %s", ref, exc)
            return None
        if not data_url.startswith("data:image/"):
            return None
        try:
            os.makedirs(self.image_cache_dir, exist_ok=True)
            with open(self._image_cache_path(ref), "w", encoding="ascii") as f:
                f.write(data_url)
        except OSError as exc:
            logger.warning("画像キャッシュの保存に失敗: %s", exc)
        return data_url

    @staticmethod
    def _build_user_content(text: str, image_refs: Optional[List[str]] = None) -> Any:
        """LLMに渡す user content。画像が無ければ従来どおり文字列にする。"""
        if not image_refs:
            return text
        parts: List[Dict[str, Any]] = [{"type": "text", "text": text}]
        for ref in image_refs:
            parts.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"{IMAGE_REF_SCHEME}{ref}"},
                }
            )
        return parts

    def _register_attachments(self, channel_id: str, message: discord.Message) -> List[str]:
        """添付を登録し、メインLLMへ直接添付する画像の参照ID一覧を返す。"""
        if not message.attachments:
            return []

        refs = self.attachment_refs.setdefault(channel_id, {})
        image_refs: List[str] = []
        for index, attachment in enumerate(message.attachments):
            ref = self._attachment_ref(attachment, index)
            refs[ref] = self._attachment_url(attachment)
            content_type = (attachment.content_type or "").lower()
            if (
                self.main_llm_vision
                and content_type.startswith("image/")
                and len(image_refs) < self.max_images_per_message
            ):
                try:
                    if self._cache_attachment_image(attachment, ref):
                        image_refs.append(ref)
                    else:
                        logger.warning("画像を直接添付できませんでした: %s", ref)
                except Exception as exc:
                    logger.warning("画像の取得に失敗 (%s): %s", ref, exc)

        if channel_id not in self.contexts:
            self.contexts[channel_id] = {
                "messages": [],
                "last_updated": datetime.now(timezone.utc).isoformat(),
            }
        self.contexts[channel_id]["attachments"] = refs
        save_contexts(self.contexts)
        return image_refs

    def _build_user_prompt(
        self, message: discord.Message, attached_images: Optional[List[str]] = None
    ) -> str:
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
            if attached_images is None:
                directly_attached = getattr(self, "main_llm_vision", False)
            else:
                directly_attached = bool(attached_images)
            if directly_attached:
                lines.append(
                    "画像はこのユーザーメッセージに直接添付されています。"
                    "画像について答えるときは vision_analyze を呼ばず、添付された画像をそのまま見てください。"
                )
            else:
                lines.append(
                    "画像について質問された場合は、画像参照IDを vision_analyze の image_url に渡してください。"
                )
        return "\n".join(lines)

    def _resolve_messages_images(
        self, messages: List[Dict[str, Any]], channel_id: str
    ) -> List[Dict[str, Any]]:
        """履歴中の画像参照を data URL に置き換える。

        リクエスト全体で MAIN_LLM_MAX_IMAGES 枚を超える場合は、古い画像から落とす。
        """
        if not self.main_llm_vision:
            return self._strip_image_parts(messages)

        # 新しい画像を優先して残すため、後ろから参照を集める。
        ordered_refs: List[str] = []
        for message in reversed(messages):
            content = message.get("content")
            if not isinstance(content, list):
                continue
            for part in reversed(content):
                if not isinstance(part, dict) or part.get("type") != "image_url":
                    continue
                url = str((part.get("image_url") or {}).get("url", ""))
                if url.startswith(IMAGE_REF_SCHEME):
                    ref = url[len(IMAGE_REF_SCHEME):]
                    if ref and ref not in ordered_refs:
                        ordered_refs.append(ref)

        keep = set(ordered_refs[: self.max_images_per_request])
        resolved: Dict[str, Optional[str]] = {}
        output: List[Dict[str, Any]] = []
        for message in messages:
            content = message.get("content")
            if not isinstance(content, list):
                output.append(message)
                continue

            new_parts: List[Dict[str, Any]] = []
            for part in content:
                if not isinstance(part, dict) or part.get("type") != "image_url":
                    new_parts.append(part)
                    continue
                url = str((part.get("image_url") or {}).get("url", ""))
                if not url.startswith(IMAGE_REF_SCHEME):
                    new_parts.append(part)
                    continue
                ref = url[len(IMAGE_REF_SCHEME):]
                if ref not in keep:
                    # 上限を超えた古い画像は落とす（本文は残す）。
                    continue
                if ref not in resolved:
                    resolved[ref] = self._resolve_image_ref(channel_id, ref)
                data_url = resolved[ref]
                if data_url:
                    new_parts.append(
                        {"type": "image_url", "image_url": {"url": data_url}}
                    )
                else:
                    new_parts.append(
                        {"type": "text", "text": f"[画像 {ref} を読み込めませんでした]"}
                    )

            output.append({**message, "content": new_parts})
        return output

    @staticmethod
    def _strip_image_parts(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """画像非対応のメインLLM向けに、image_url パーツをテキスト注記へ置き換える。"""
        output: List[Dict[str, Any]] = []
        for message in messages:
            content = message.get("content")
            if not isinstance(content, list):
                output.append(message)
                continue
            parts: List[Dict[str, Any]] = []
            for part in content:
                if isinstance(part, dict) and part.get("type") == "image_url":
                    url = str((part.get("image_url") or {}).get("url", ""))
                    ref = url[len(IMAGE_REF_SCHEME):] if url.startswith(IMAGE_REF_SCHEME) else "画像"
                    parts.append(
                        {"type": "text", "text": f"[画像 {ref} は直接添付されていません]"}
                    )
                else:
                    parts.append(part)
            text_only = all(
                isinstance(part, dict) and part.get("type") == "text" for part in parts
            )
            content_out: Any = (
                "".join(str(part.get("text", "")) for part in parts)
                if text_only
                else parts
            )
            output.append({**message, "content": content_out})
        return output


    def _resolve_attachment_url(self, channel_id: str, image_url: str) -> str:
        """参照ID、または変形されたDiscord CDN URLを元の署名付きURLへ戻す。"""
        candidate = image_url.strip()
        if candidate.startswith(IMAGE_REF_SCHEME):
            candidate = candidate[len(IMAGE_REF_SCHEME):]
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
        prompt: Any,
        should_cancel=None,
    ) -> str:
        prompt_text, image_refs = self._normalize_prompt(prompt)
        history = self.get_messages(channel_id)

        def run_chat():
            messages = [{"role": "system", "content": SYSTEM_PROMPT + TOOL_SYSTEM_PROMPT}]
            messages.extend(history)
            messages.append(
                {"role": "user", "content": self._build_user_content(prompt_text, image_refs)}
            )
            # 参照IDのままLLMへ渡さず、ここで実画像（data URL）へ解決する。
            messages = self._resolve_messages_images(messages, channel_id)
            return self.midori.chat_with_tools(
                messages,
                tool_definitions(),
                dispatch_tool,
                max_tokens=20000,
                max_rounds=self.tool_max_rounds,
                should_cancel=should_cancel,
                session_id=self._opencode_session_id(channel_id),
            )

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
            response = await loop.run_in_executor(None, run_chat)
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

        image_refs = await asyncio.get_running_loop().run_in_executor(
            None, self._register_attachments, channel_id, message
        )
        user_prompt = {
            "text": self._build_user_prompt(message, attached_images=image_refs),
            "images": image_refs,
        }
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

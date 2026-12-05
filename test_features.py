import json
import os
import socket
import tempfile
import unittest
from collections import defaultdict
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import requests

from discord_bot import MidoriDiscordBot
from midori_client import LLMError, MidoriClient
from web_tools import WebTools, _ReadableHTMLParser, _validate_public_url, tool_definitions


def write_env(directory: str, content: str) -> str:
    path = os.path.join(directory, ".env")
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    return path


class FeatureTests(unittest.TestCase):
    @patch("midori_client.requests.post")
    def test_post_chat_records_model_and_prefill_decode_metrics(self, post):
        timings = {
            "prompt_n": 23,
            "prompt_per_second": 219.3,
            "predicted_n": 10,
            "predicted_per_second": 31.7,
        }
        response = Mock()
        response.status_code = 200
        response.json.return_value = {
            "model": "model-returned-by-server",
            "timings": timings,
            "choices": [{"message": {"role": "assistant", "content": "ok"}}],
        }
        post.return_value = response
        client = object.__new__(MidoriClient)

        message = client._post_chat(
            "http://127.0.0.1:47832/v1/chat/completions",
            {"messages": []},
            {"Content-Type": "application/json"},
            label="ローカルLLM",
        )

        self.assertEqual(message["content"], "ok")
        self.assertEqual(
            client.last_request_stats,
            {"model": "model-returned-by-server", "timings": timings},
        )

    def test_status_shows_returned_model_and_prefill_decode_rates(self):
        bot = object.__new__(MidoriDiscordBot)
        midori = object.__new__(MidoriClient)
        midori.provider_select = False
        midori.last_request_stats = {
            "model": "model-returned-by-server",
            "timings": {
                "prompt_per_second": 219.3,
                "predicted_per_second": 31.7,
            },
        }
        bot.midori = midori
        bot.main_llm_vision = True
        bot.contexts = {}

        status = bot._format_status("channel-1")

        self.assertIn("model-returned-by-server", status)
        self.assertIn("Prefill: 219.3 tok/s", status)
        self.assertIn("Decode: 31.7 tok/s", status)

    def test_status_marks_model_and_rates_unavailable_before_first_response(self):
        bot = object.__new__(MidoriDiscordBot)
        midori = object.__new__(MidoriClient)
        midori.provider_select = False
        midori.last_request_stats = None
        bot.midori = midori
        bot.main_llm_vision = True
        bot.contexts = {}

        status = bot._format_status("channel-1")

        self.assertIn("直近応答モデル: まだ取得なし", status)
        self.assertIn("Prefill: 未取得", status)
        self.assertIn("Decode: 未取得", status)

    def test_chat_with_tools_does_not_return_thinking_markers_or_reasoning(self):
        client = object.__new__(MidoriClient)
        client._call_llm_message = Mock(
            return_value={
                "role": "assistant",
                "content": "<think>内部推論</think>回答です。</think>",
                "reasoning_content": "reasoning field must stay hidden",
            }
        )

        result = client.chat_with_tools(
            [{"role": "user", "content": "こんにちは"}],
            tool_definitions(),
            Mock(),
        )

        self.assertEqual(result, "回答です。")

    def test_unclosed_thinking_block_is_not_returned(self):
        self.assertEqual(
            MidoriClient._content_to_text("前文 <think>途中で切れた推論"),
            "前文",
        )

    def test_tool_definitions_include_requested_tools(self):
        names = {tool["function"]["name"] for tool in tool_definitions()}
        self.assertEqual(names, {"web_search", "web_fetch", "vision_analyze"})

    @patch("web_tools.urllib3.HTTPSConnectionPool")
    def test_brave_search_uses_subscription_header_and_maps_results(self, pool_cls):
        pool = pool_cls.return_value
        raw_response = Mock()
        raw_response.status = 200
        raw_response.headers = {}
        raw_response.stream.return_value = [
            json.dumps(
                {
                    "web": {
                        "results": [
                            {
                                "title": "Brave result",
                                "url": "https://example.com/result",
                                "description": "A search result",
                            }
                        ]
                    }
                }
            ).encode("utf-8")
        ]
        pool.urlopen.return_value = raw_response

        from web_tools import WebTools

        tools = WebTools(
            {
                "BRAVE_SEARCH_API_KEY": "dummy-key",
                "BRAVE_SEARCH_COUNTRY": "JP",
                "BRAVE_SEARCH_LANG": "ja",
            }
        )
        result = tools.search("検索テスト", 3)

        self.assertEqual(result["provider"], "brave")
        self.assertEqual(result["results"][0]["url"], "https://example.com/result")
        # urlopen は ('GET', path, headers=...) の位置/キーワード引数で呼ばれる
        positional = pool.urlopen.call_args.args
        self.assertEqual(positional[0], "GET")
        request_headers = pool.urlopen.call_args.kwargs["headers"]
        self.assertEqual(request_headers["X-Subscription-Token"], "dummy-key")
        self.assertEqual(request_headers["Host"], "api.search.brave.com")
        # IPピン留め: HTTPSConnectionPool の host 引数が IP リテラルになっている
        pool_init_kwargs = pool_cls.call_args.kwargs
        self.assertNotEqual(pool_init_kwargs["host"], "api.search.brave.com")
        import ipaddress
        ipaddress.ip_address(pool_init_kwargs["host"])  # パースできれば IP
        self.assertEqual(pool_init_kwargs["assert_hostname"], "api.search.brave.com")
        self.assertEqual(pool_init_kwargs["port"], 443)

    def test_non_ascii_brave_key_returns_configuration_error(self):
        from web_tools import WebTools

        result = json.loads(
            WebTools({"BRAVE_SEARCH_API_KEY": "ここにキー"}).run(
                "web_search",
                {"query": "テスト"},
            )
        )

        self.assertIn("BRAVE_SEARCH_API_KEY", result["error"])
        self.assertIn("ASCII", result["error"])

    def test_tool_call_loop_returns_final_answer(self):
        client = object.__new__(MidoriClient)
        responses = iter(
            [
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call-1",
                            "type": "function",
                            "function": {
                                "name": "web_search",
                                "arguments": '{"query":"Hermes Agent"}',
                            },
                        }
                    ],
                },
                {"role": "assistant", "content": "検索結果を確認したよ。"},
            ]
        )
        client._call_llm_message = Mock(side_effect=lambda *args, **kwargs: next(responses))

        calls = []

        def handler(name, arguments):
            calls.append((name, arguments))
            return '{"results":[]}'

        result = client.chat_with_tools(
            [{"role": "user", "content": "調べて"}],
            tool_definitions(),
            handler,
            session_id="session-1",
        )

        self.assertEqual(result, "検索結果を確認したよ。")
        self.assertEqual(calls, [("web_search", {"query": "Hermes Agent"})])
        self.assertEqual(client._call_llm_message.call_count, 2)
        second_messages = client._call_llm_message.call_args_list[1].args[0]
        self.assertEqual(second_messages[-1]["role"], "tool")
        self.assertEqual(second_messages[-1]["tool_call_id"], "call-1")
        # セッションIDは毎ラウンド渡る（OpenCode Go の x-opencode-session 用）
        for call in client._call_llm_message.call_args_list:
            self.assertEqual(call.kwargs["session_id"], "session-1")

    def test_tool_loop_honors_cancellation_before_llm_call(self):
        client = object.__new__(MidoriClient)
        client._call_llm_message = Mock()

        with self.assertRaises(LLMError):
            client.chat_with_tools(
                [{"role": "user", "content": "長いタスク"}],
                tool_definitions(),
                Mock(),
                should_cancel=lambda: True,
            )

        client._call_llm_message.assert_not_called()

    def test_combine_pending_prompts_keeps_message_order_and_sender_context(self):
        combined = MidoriDiscordBot._combine_pending_prompts(
            [
                "[Discordユーザーメッセージ]\n本文: 最初の依頼",
                "[Discordユーザーメッセージ]\n本文: 追加の条件",
            ]
        )

        self.assertIn("[途中で届いたメッセージ 1]", combined["text"])
        self.assertIn("[途中で届いたメッセージ 2]", combined["text"])
        self.assertLess(
            combined["text"].index("最初の依頼"),
            combined["text"].index("追加の条件"),
        )

    def test_combine_pending_prompts_keeps_images(self):
        combined = MidoriDiscordBot._combine_pending_prompts(
            [
                {"text": "1枚目", "images": ["discord_attachment:1"]},
                {"text": "2枚目", "images": ["discord_attachment:2", "discord_attachment:1"]},
            ]
        )

        self.assertEqual(
            combined["images"],
            ["discord_attachment:1", "discord_attachment:2"],
        )

    def test_user_prompt_contains_sender_identity_and_attachment(self):
        bot = SimpleNamespace(
            user=SimpleNamespace(id=999),
            _attachment_ref=MidoriDiscordBot._attachment_ref,
        )
        message = SimpleNamespace(
            author=SimpleNamespace(display_name="表示名", name="user_name", id=123),
            guild=SimpleNamespace(name="テストサーバー"),
            channel=SimpleNamespace(id=456),
            content="<@999> この画像を見て",
            attachments=[
                SimpleNamespace(
                    id=123,
                    filename="image.png",
                    content_type="image/png",
                    url="https://cdn.discordapp.com/image.png",
                )
            ],
        )

        prompt = MidoriDiscordBot._build_user_prompt(bot, message)

        self.assertIn("送信者表示名: 表示名", prompt)
        self.assertIn("Discordユーザー名: user_name", prompt)
        self.assertIn("DiscordユーザーID: 123", prompt)
        self.assertIn("本文: この画像を見て", prompt)
        self.assertIn("画像参照ID=discord_attachment:123", prompt)
        self.assertNotIn("https://cdn.discordapp.com/image.png", prompt)
        self.assertNotIn("<@999>", prompt)

    def test_user_prompt_marks_image_as_directly_attached(self):
        bot = SimpleNamespace(
            user=None,
            main_llm_vision=True,
            _attachment_ref=MidoriDiscordBot._attachment_ref,
        )
        message = SimpleNamespace(
            author=SimpleNamespace(display_name="表示名", name="user_name", id=123),
            guild=None,
            channel=SimpleNamespace(id=456),
            content="これ何？",
            attachments=[
                SimpleNamespace(
                    id=77,
                    filename="photo.jpg",
                    content_type="image/jpeg",
                    url="https://cdn.discordapp.com/photo.jpg",
                )
            ],
        )

        prompt = MidoriDiscordBot._build_user_prompt(bot, message)

        self.assertIn("直接添付されています", prompt)

    def test_attachment_reference_restores_original_signed_url(self):
        original = "https://cdn.discordapp.com/attachments/1/2/image.png?ex=original"
        bot = SimpleNamespace(
            attachment_refs={"channel-1": {"discord_attachment:2": original}}
        )

        by_ref = MidoriDiscordBot._resolve_attachment_url(bot, "channel-1", "discord_attachment:2")
        by_changed_query = MidoriDiscordBot._resolve_attachment_url(
            bot,
            "channel-1",
            "https://cdn.discordapp.com/attachments/1/2/image.png?ex=corrupted",
        )

        self.assertEqual(by_ref, original)
        self.assertEqual(by_changed_query, original)

    def test_attachment_proxy_url_is_preferred(self):
        proxy = "https://media.discordapp.net/attachments/1/2/image.png?ex=proxy"
        attachment = SimpleNamespace(
            url="https://cdn.discordapp.com/attachments/1/2/image.png?ex=cdn",
            proxy_url=proxy,
        )
        self.assertEqual(MidoriDiscordBot._attachment_url(attachment), proxy)

    def test_web_parser_removes_script_and_extracts_title(self):
        parser = _ReadableHTMLParser()
        parser.feed(
            "<html><head><title> Example </title><script>ignore()</script></head>"
            "<body><h1>見出し</h1><p>本文&nbsp;テキスト</p></body></html>"
        )
        self.assertEqual(parser.title.strip(), "Example")
        self.assertIn("見出し", parser.text)
        self.assertIn("本文 テキスト", parser.text)
        self.assertNotIn("ignore", parser.text)

    def test_private_url_is_rejected(self):
        # IP ピン留め方式では _resolve_global_ip がプライベートIPを弾く
        from web_tools import _resolve_global_ip, _validate_public_url, ToolError

        # IP リテラルは即拒否
        with self.assertRaises(ToolError):
            _resolve_global_ip("127.0.0.1")
        with self.assertRaises(ToolError):
            _resolve_global_ip("10.0.0.5")
        with self.assertRaises(ToolError):
            _resolve_global_ip("169.254.169.254")  # AWS metadata
        # URL バリデーション自体は通る(parse 結果を返す)
        parsed = _validate_public_url("http://127.0.0.1:1234/secret")
        self.assertEqual(parsed.scheme, "http")

    @patch("web_tools.socket.getaddrinfo")
    def test_resolve_global_ip_picks_first_public_ip(self, gai):
        # 通常時: 最初のグローバル IP が採用される
        gai.return_value = [
            (socket.AF_INET, None, None, None, ("93.184.216.34", 0)),
            (socket.AF_INET, None, None, None, ("127.0.0.1", 0)),  # 末尾の loopback は無視される
        ]
        from web_tools import _resolve_global_ip
        self.assertEqual(_resolve_global_ip("example.test"), "93.184.216.34")

    @patch("web_tools.socket.getaddrinfo")
    def test_resolve_global_ip_blocks_all_private(self, gai):
        # 全部プライベートなら拒否
        gai.return_value = [
            (socket.AF_INET, None, None, None, ("10.0.0.1", 0)),
            (socket.AF_INET, None, None, None, ("127.0.0.1", 0)),
        ]
        from web_tools import _resolve_global_ip, ToolError
        with self.assertRaises(ToolError):
            _resolve_global_ip("evil.test")

    @patch("web_tools.socket.getaddrinfo")
    def test_resolve_global_ip_is_single_shot(self, gai):
        """DNS rebinding 対策: 解決は1回のみ。2回目以降は呼んでも結果は変わらない。"""
        # 最初の問い合わせだけグローバルIP、以降の問い合わせはローカルIP
        calls = {"n": 0}

        def fake_gai(host, port, type):
            calls["n"] += 1
            if calls["n"] == 1:
                return [(socket.AF_INET, None, None, None, ("93.184.216.34", 0))]
            return [(socket.AF_INET, None, None, None, ("127.0.0.1", 0))]

        gai.side_effect = fake_gai
        from web_tools import _resolve_global_ip
        first = _resolve_global_ip("rebind.test")
        self.assertEqual(first, "93.184.216.34")
        # 関数は1回しか gai を呼んでいないこと(= 2回目の名前解決に依存していない)
        self.assertEqual(calls["n"], 1)

    @patch("midori_client.requests.post")
    def test_vision_request_uses_selected_model_and_image_parts(self, post):
        client = object.__new__(MidoriClient)
        client.opencode_go_api_key = "test-key"
        client.opencode_go_url = "https://opencode.ai/inference/go/openai/v1/chat/completions"
        client.opencode_go_vision_model = "default-vision"
        client.opencode_go_vision_fallback_model = "kimi-k2.6"
        response = Mock()
        response.json.return_value = {"choices": [{"message": {"content": "画像の説明"}}]}
        post.return_value = response

        result = client.vision_analyze(
            "data:image/png;base64,AAAA",
            "何が写っている？",
            model="custom-vision-model",
        )

        self.assertEqual(result, "画像の説明")
        payload = post.call_args.kwargs["json"]
        self.assertEqual(payload["model"], "custom-vision-model")
        self.assertEqual(payload["temperature"], 1.0)
        self.assertEqual(payload["messages"][0]["content"][1]["type"], "image_url")
        self.assertEqual(payload["messages"][0]["content"][1]["image_url"]["url"], "data:image/png;base64,AAAA")

    @patch("midori_client.requests.post")
    def test_vision_503_falls_back_to_configured_vision_model(self, post):
        client = object.__new__(MidoriClient)
        client.opencode_go_api_key = "test-key"
        client.opencode_go_url = "https://opencode.ai/inference/go/openai/v1/chat/completions"
        client.opencode_go_vision_model = "grok-4.5"
        client.opencode_go_vision_fallback_model = "kimi-k2.6"

        failed = Mock()
        failed.raise_for_status.side_effect = requests.exceptions.HTTPError(
            response=SimpleNamespace(status_code=503)
        )
        succeeded = Mock()
        succeeded.json.return_value = {"choices": [{"message": {"content": "フォールバック成功"}}]}
        post.side_effect = [failed, succeeded]

        result = client.vision_analyze("data:image/png;base64,AAAA", "画像を説明して")

        self.assertEqual(result, "フォールバック成功")
        models = [call.kwargs["json"]["model"] for call in post.call_args_list]
        self.assertEqual(models, ["grok-4.5", "kimi-k2.6"])

    def test_web_tools_unknown_tool_returns_json_error(self):
        tools = WebTools({})
        result = json.loads(tools.run("unknown", {}))
        self.assertIn("error", result)


class ProviderSelectionTests(unittest.TestCase):
    def _response(self, message):
        response = Mock()
        response.status_code = 200
        response.json.return_value = {"choices": [{"message": message}]}
        return response

    @patch("midori_client.requests.post")
    def test_opencode_go_uses_new_inference_api_and_session_header(self, post):
        with tempfile.TemporaryDirectory() as tmp:
            env_path = write_env(
                tmp,
                "\n".join(
                    [
                        "PROVIDER_SELECT=1",
                        "OPENCODE_GO_API_KEY=test-key",
                        "OPENCODE_GO_MODEL=deepseek-v4.1-flash",
                        "OPENCODE_GO_TEMPERATURE=1.0",
                    ]
                ),
            )
            client = MidoriClient(env_path)
            post.return_value = self._response({"role": "assistant", "content": "ok"})

            message = client._call_llm_message(
                [{"role": "user", "content": "こんにちは"}],
                session_id="ses-channel-1",
            )

        self.assertEqual(message["content"], "ok")
        args, kwargs = post.call_args
        self.assertEqual(
            args[0],
            "https://opencode.ai/inference/go/openai/v1/chat/completions",
        )
        self.assertEqual(kwargs["json"]["model"], "deepseek-v4.1-flash")
        self.assertEqual(kwargs["json"]["temperature"], 1.0)
        self.assertEqual(kwargs["headers"]["x-opencode-session"], "ses-channel-1")
        self.assertEqual(kwargs["headers"]["Authorization"], "Bearer test-key")

    @patch("midori_client.requests.post")
    def test_provider_select_zero_uses_local_endpoint_without_session_header(self, post):
        with tempfile.TemporaryDirectory() as tmp:
            env_path = write_env(
                tmp,
                "\n".join(
                    [
                        "PROVIDER_SELECT=0",
                        "LLM_URL=http://127.0.0.1:1234/v1/chat/completions",
                        "MODEL_ID=local-model",
                        "LLM_TEMPERATURE=1.2",
                    ]
                ),
            )
            client = MidoriClient(env_path)
            post.return_value = self._response({"role": "assistant", "content": "ok"})

            client._call_llm_message(
                [{"role": "user", "content": "こんにちは"}],
                session_id="ses-channel-1",
            )

        args, kwargs = post.call_args
        self.assertEqual(args[0], "http://127.0.0.1:1234/v1/chat/completions")
        self.assertEqual(kwargs["json"]["model"], "local-model")
        self.assertEqual(kwargs["json"]["temperature"], 1.2)
        self.assertNotIn("x-opencode-session", kwargs["headers"])

    @patch("midori_client.requests.post")
    def test_lowercase_hyphen_provider_select_is_accepted(self, post):
        with tempfile.TemporaryDirectory() as tmp:
            env_path = write_env(
                tmp,
                "\n".join(
                    [
                        "provider-select=1",
                        "OPENCODE_GO_API_KEY=test-key",
                    ]
                ),
            )
            client = MidoriClient(env_path)
            post.return_value = self._response({"role": "assistant", "content": "ok"})

            client._call_llm_message([{"role": "user", "content": "hi"}])

        self.assertTrue(client.provider_select)
        self.assertTrue(
            post.call_args.args[0].startswith("https://opencode.ai/inference/go/")
        )

    @patch("midori_client.requests.post")
    def test_legacy_zen_url_is_migrated_to_inference_api(self, post):
        with tempfile.TemporaryDirectory() as tmp:
            env_path = write_env(
                tmp,
                "\n".join(
                    [
                        "PROVIDER_SELECT=1",
                        "OPENCODE_GO_API_KEY=test-key",
                        "OPENCODE_GO_URL=https://opencode.ai/zen/go/v1/chat/completions",
                    ]
                ),
            )
            client = MidoriClient(env_path)
            post.return_value = self._response({"role": "assistant", "content": "ok"})
            client._call_llm_message([{"role": "user", "content": "hi"}])

        self.assertEqual(
            client.opencode_go_url,
            "https://opencode.ai/inference/go/openai/v1/chat/completions",
        )
        self.assertEqual(
            post.call_args.args[0],
            "https://opencode.ai/inference/go/openai/v1/chat/completions",
        )

    @patch("midori_client.requests.post")
    def test_image_parts_are_sent_to_main_llm(self, post):
        with tempfile.TemporaryDirectory() as tmp:
            env_path = write_env(
                tmp,
                "PROVIDER_SELECT=1\nOPENCODE_GO_API_KEY=test-key\n",
            )
            client = MidoriClient(env_path)
            post.return_value = self._response({"role": "assistant", "content": "赤だね"})

            content = [
                {"type": "text", "text": "何色？"},
                {
                    "type": "image_url",
                    "image_url": {"url": "data:image/png;base64,AAAA"},
                },
            ]
            client._call_llm_message([{"role": "user", "content": content}])

        payload = post.call_args.kwargs["json"]
        self.assertEqual(payload["messages"][0]["content"], content)


class ImagePipelineTests(unittest.TestCase):
    def _bot(self, cache_dir, max_images=6):
        bot = object.__new__(MidoriDiscordBot)
        bot.image_cache_dir = cache_dir
        bot.main_llm_vision = True
        bot.max_images_per_request = max_images
        bot.max_images_per_message = 4
        bot.attachment_refs = {}
        bot.contexts = {}
        return bot

    def _write_cache(self, bot, ref, data_url="data:image/png;base64,AAAA"):
        path = bot._image_cache_path(ref)
        with open(path, "w", encoding="ascii") as f:
            f.write(data_url)
        return data_url

    def test_register_attachments_caches_image_and_returns_ref(self):
        with tempfile.TemporaryDirectory() as tmp:
            bot = self._bot(tmp)
            bot.web_tools = SimpleNamespace(  # type: ignore[assignment]
                fetch_image_as_data_url=lambda url: "data:image/png;base64,AAAA"
            )
            message = SimpleNamespace(
                attachments=[
                    SimpleNamespace(
                        id=11,
                        filename="x.png",
                        content_type="image/png",
                        proxy_url="https://media.discordapp.net/x.png",
                        url="https://cdn.discordapp.com/x.png",
                    ),
                    SimpleNamespace(
                        id=12,
                        filename="note.txt",
                        content_type="text/plain",
                        proxy_url="https://media.discordapp.net/note.txt",
                        url="https://cdn.discordapp.com/note.txt",
                    ),
                ]
            )

            with patch("discord_bot.save_contexts"):
                refs = bot._register_attachments("channel-1", message)

            self.assertEqual(refs, ["discord_attachment:11"])
            self.assertTrue(os.path.exists(bot._image_cache_path("discord_attachment:11")))
            self.assertIn("discord_attachment:12", bot.attachment_refs["channel-1"])

    def test_add_exchange_stores_reference_not_base64(self):
        with tempfile.TemporaryDirectory() as tmp:
            bot = self._bot(tmp)
            ref = "discord_attachment:5"
            with patch("discord_bot.save_contexts"):
                bot.add_exchange(
                    "channel-1",
                    {"text": "この画像は？", "images": [ref]},
                    "かわいいね",
                )

            stored = bot.contexts["channel-1"]["messages"][0]["content"]

        self.assertEqual(stored[0], {"type": "text", "text": "この画像は？"})
        self.assertEqual(
            stored[1]["image_url"]["url"],
            f"attachment://{ref}",
        )
        self.assertFalse(stored[1]["image_url"]["url"].startswith("data:"))

    def test_resolve_messages_images_replaces_reference_with_data_url(self):
        with tempfile.TemporaryDirectory() as tmp:
            bot = self._bot(tmp)
            ref = "discord_attachment:9"
            data_url = self._write_cache(bot, ref)
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "見て"},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"attachment://{ref}"},
                        },
                    ],
                }
            ]

            resolved = bot._resolve_messages_images(messages, "channel-1")

        self.assertEqual(resolved[0]["content"][1]["image_url"]["url"], data_url)
        # 元の履歴（参照ID）は書き換えない
        self.assertEqual(
            messages[0]["content"][1]["image_url"]["url"],
            f"attachment://{ref}",
        )

    def test_oldest_images_are_dropped_over_request_budget(self):
        with tempfile.TemporaryDirectory() as tmp:
            bot = self._bot(tmp, max_images=1)
            older = "discord_attachment:1"
            newer = "discord_attachment:2"
            self._write_cache(bot, older)
            self._write_cache(bot, newer)
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"attachment://{older}"}}
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"attachment://{newer}"}}
                    ],
                },
            ]

            resolved = bot._resolve_messages_images(messages, "channel-1")

        self.assertEqual(resolved[0]["content"], [])
        self.assertEqual(
            resolved[1]["content"][0]["image_url"]["url"],
            "data:image/png;base64,AAAA",
        )

    def test_vision_disabled_strips_image_parts(self):
        with tempfile.TemporaryDirectory() as tmp:
            bot = self._bot(tmp)
            bot.main_llm_vision = False
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "見て"},
                        {
                            "type": "image_url",
                            "image_url": {"url": "attachment://discord_attachment:1"},
                        },
                    ],
                }
            ]

            resolved = bot._resolve_messages_images(messages, "channel-1")

        self.assertIsInstance(resolved[0]["content"], str)
        self.assertIn("直接添付されていません", resolved[0]["content"])


class AsyncFeatureTests(unittest.IsolatedAsyncioTestCase):
    async def test_new_prompt_cancels_stale_batch_and_rethinks_both_messages(self):
        bot = object.__new__(MidoriDiscordBot)
        bot.pending_prompts = defaultdict(list, {"channel-1": ["最初の依頼"]})
        bot.channel_workers = {}
        bot.active_cancellations = {}
        bot.add_exchange = Mock()
        bot._send_response = AsyncMock()

        class FakeTyping:
            async def __aenter__(self):
                return self

            async def __aexit__(self, exc_type, exc, tb):
                return False

        class FakeChannel:
            def typing(self):
                return FakeTyping()

        calls = []

        async def fake_generate_response(channel_id, prompt, should_cancel=None):
            calls.append(prompt)
            if len(calls) == 1:
                bot.pending_prompts[channel_id].append("追加の依頼")
                bot.active_cancellations[channel_id].set()
                return "古い応答"
            return "統合後の応答"

        bot.generate_response = fake_generate_response
        channel = FakeChannel()

        await bot._process_channel_queue("channel-1", channel)

        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0]["text"], "最初の依頼")
        self.assertIn("最初の依頼", calls[1]["text"])
        self.assertIn("追加の依頼", calls[1]["text"])
        bot._send_response.assert_awaited_once_with(channel, "統合後の応答")
        bot.add_exchange.assert_called_once()


if __name__ == "__main__":
    unittest.main()

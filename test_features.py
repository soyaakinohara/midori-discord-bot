import json
import socket
import unittest
from collections import defaultdict
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import requests

from discord_bot import MidoriDiscordBot
from midori_client import LLMError, MidoriClient
from web_tools import WebTools, _ReadableHTMLParser, _validate_public_url, tool_definitions


class FeatureTests(unittest.TestCase):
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
        )

        self.assertEqual(result, "検索結果を確認したよ。")
        self.assertEqual(calls, [("web_search", {"query": "Hermes Agent"})])
        self.assertEqual(client._call_llm_message.call_count, 2)
        second_messages = client._call_llm_message.call_args_list[1].args[0]
        self.assertEqual(second_messages[-1]["role"], "tool")
        self.assertEqual(second_messages[-1]["tool_call_id"], "call-1")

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

        self.assertIn("[途中で届いたメッセージ 1]", combined)
        self.assertIn("[途中で届いたメッセージ 2]", combined)
        self.assertLess(combined.index("最初の依頼"), combined.index("追加の条件"))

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
        client.opencode_go_url = "https://opencode.ai/zen/go/v1/chat/completions"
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
    def test_grok_503_falls_back_to_configured_vision_model(self, post):
        client = object.__new__(MidoriClient)
        client.opencode_go_api_key = "test-key"
        client.opencode_go_url = "https://opencode.ai/zen/go/v1/chat/completions"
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
        self.assertEqual(calls[0], "最初の依頼")
        self.assertIn("最初の依頼", calls[1])
        self.assertIn("追加の依頼", calls[1])
        bot._send_response.assert_awaited_once_with(channel, "統合後の応答")
        bot.add_exchange.assert_called_once()


if __name__ == "__main__":
    unittest.main()

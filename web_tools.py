"""安全性を考慮した web_search / web_fetch ツール実装。

DNS rebinding 対策:
- リクエストごとにホスト名を1回だけ名前解決し、最初に出てきたグローバルIPだけを採用
- HTTP/HTTPS ともに、その IP にだけ接続(SNI / Host ヘッダーは元のホスト名を維持)
- リダイレクトの hop ごとに再検証・再ピン留めを行う
"""

from __future__ import annotations

import base64
import html
import ipaddress
import json
import mimetypes
import re
import socket
import ssl
import urllib.parse
from html.parser import HTMLParser
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, unquote, urljoin, urlparse

import urllib3


class ToolError(RuntimeError):
    """AI に返してよい、利用者向けのツールエラー。"""


class _DuckDuckGoParser(HTMLParser):
    """DuckDuckGo HTML 版の検索結果を必要な部分だけ抽出する。"""

    def __init__(self) -> None:
        super().__init__()
        self.results: List[Dict[str, str]] = []
        self._capture: Optional[str] = None
        self._capture_tag: Optional[str] = None
        self._buffer: List[str] = []
        self._href = ""

    def handle_starttag(self, tag: str, attrs: List[tuple[str, Optional[str]]]) -> None:
        attributes = dict(attrs)
        classes = set((attributes.get("class") or "").split())

        if tag == "a" and "result__a" in classes:
            self._capture = "title"
            self._capture_tag = "a"
            self._buffer = []
            self._href = attributes.get("href") or ""
        elif "result__snippet" in classes:
            self._capture = "snippet"
            self._capture_tag = tag
            self._buffer = []

    def handle_endtag(self, tag: str) -> None:
        if tag != self._capture_tag:
            return

        text = re.sub(r"\s+", " ", html.unescape("".join(self._buffer))).strip()
        if self._capture == "title" and text:
            self.results.append(
                {
                    "title": text,
                    "url": _unwrap_search_url(self._href),
                    "snippet": "",
                }
            )
        elif self._capture == "snippet" and text and self.results:
            self.results[-1]["snippet"] = text

        self._capture = None
        self._capture_tag = None
        self._buffer = []

    def handle_data(self, data: str) -> None:
        if self._capture:
            self._buffer.append(data)


class _ReadableHTMLParser(HTMLParser):
    """HTML から title と本文テキストを抽出する簡易リーダー。"""

    _IGNORED_TAGS = {"script", "style", "noscript", "svg", "template"}
    _BLOCK_TAGS = {
        "address",
        "article",
        "aside",
        "blockquote",
        "br",
        "div",
        "dl",
        "dt",
        "dd",
        "fieldset",
        "figcaption",
        "figure",
        "footer",
        "form",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "header",
        "hr",
        "li",
        "main",
        "nav",
        "ol",
        "p",
        "pre",
        "section",
        "table",
        "tr",
        "ul",
    }

    def __init__(self) -> None:
        super().__init__()
        self.title = ""
        self._in_title = False
        self._ignored_depth = 0
        self._parts: List[str] = []

    def handle_starttag(self, tag: str, attrs: List[tuple[str, Optional[str]]]) -> None:
        if tag in self._IGNORED_TAGS:
            self._ignored_depth += 1
        if tag == "title":
            self._in_title = True
        if self._ignored_depth == 0 and tag in self._BLOCK_TAGS:
            self._parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag == "title":
            self._in_title = False
        if self._ignored_depth == 0 and tag in self._BLOCK_TAGS:
            self._parts.append("\n")
        if tag in self._IGNORED_TAGS and self._ignored_depth:
            self._ignored_depth -= 1

    def handle_data(self, data: str) -> None:
        if self._ignored_depth:
            return
        if self._in_title:
            self.title += data
        else:
            self._parts.append(data)

    @property
    def text(self) -> str:
        text = html.unescape("".join(self._parts))
        text = text.replace("\xa0", " ")
        text = re.sub(r"[ \t\f\r]+", " ", text)
        text = re.sub(r" *\n+ *", "\n", text)
        return text.strip()


def _unwrap_search_url(url: str) -> str:
    if not url:
        return ""
    parsed = urlparse(url)
    query = parse_qs(parsed.query)
    if "uddg" in query and query["uddg"]:
        return unquote(query["uddg"][0])
    return urljoin("https://duckduckgo.com", url)


def tool_definitions() -> List[Dict[str, Any]]:
    """OpenAI Chat Completions の tools 定義。"""
    return [
        {
            "type": "function",
            "function": {
                "name": "web_search",
                "description": "インターネットを検索する。最新情報やURLが必要なときに使う。",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "検索クエリ"},
                        "max_results": {
                            "type": "integer",
                            "description": "結果件数（1〜8）",
                            "minimum": 1,
                            "maximum": 8,
                        },
                    },
                    "required": ["query"],
                    "additionalProperties": False,
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "web_fetch",
                "description": "指定URLの本文を取得し、HTMLを読みやすいテキストに変換する。",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "url": {"type": "string", "description": "取得する http(s) URL"},
                        "max_chars": {
                            "type": "integer",
                            "description": "本文の最大文字数（2000〜20000）",
                            "minimum": 2000,
                            "maximum": 20000,
                        },
                    },
                    "required": ["url"],
                    "additionalProperties": False,
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "vision_analyze",
                "description": (
                    "会話に添付されていないURL上の画像をOpenCode Goの指定モデルで解析する。"
                    "ユーザーがDiscordに添付した画像はメインLLMに直接届くため、このツールを使う必要はない。"
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "image_url": {
                            "type": "string",
                            "description": (
                                "解析する画像のURL。Discord添付画像は、メッセージに表示された "
                                "discord_attachment:... の参照IDをそのまま指定する。"
                            ),
                        },
                        "question": {"type": "string", "description": "画像について知りたいこと"},
                        "model": {
                            "type": "string",
                            "description": "OpenCode Goで使うモデル名。省略時はOPENCODE_GO_VISION_MODEL。",
                        },
                    },
                    "required": ["image_url", "question"],
                    "additionalProperties": False,
                },
            },
        },
    ]


class WebTools:
    """外部URLへのアクセスを制限付きで行うツール群。"""

    def __init__(self, env: Dict[str, str]) -> None:
        self.timeout = _bounded_float(env.get("WEB_TOOL_TIMEOUT", "20"), 5.0, 60.0)
        self.max_fetch_chars = _bounded_int(env.get("WEB_FETCH_MAX_CHARS", "12000"), 2000, 20000)
        self.max_fetch_bytes = _bounded_int(env.get("WEB_FETCH_MAX_BYTES", "4000000"), 100_000, 20_000_000)
        self.max_image_bytes = _bounded_int(env.get("VISION_MAX_IMAGE_BYTES", "8000000"), 100_000, 20_000_000)
        self.require_https = _bounded_bool(env.get("WEB_FETCH_REQUIRE_HTTPS", "false"))
        self.brave_api_key = (
            env.get("BRAVE_SEARCH_API_KEY", "").strip()
            or env.get("BRAVE_API_KEY", "").strip()
        )
        self.brave_api_url = env.get(
            "BRAVE_SEARCH_API_URL",
            "https://api.search.brave.com/res/v1/web/search",
        ).strip()
        self.brave_country = env.get("BRAVE_SEARCH_COUNTRY", "").strip()
        self.brave_search_lang = env.get("BRAVE_SEARCH_LANG", "").strip()
        self.brave_safesearch = env.get("BRAVE_SEARCH_SAFESEARCH", "moderate").strip()
        self.user_agent = env.get(
            "WEB_USER_AGENT",
            "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
            "Chrome/131.0 Safari/537.36",
        )

    def run(self, name: str, arguments: Dict[str, Any]) -> str:
        """ツールを実行し、LLMに渡すJSON文字列を返す。"""
        try:
            if name == "web_search":
                result = self.search(
                    str(arguments.get("query", "")),
                    _bounded_int(arguments.get("max_results", 5), 5, 1, 8),
                )
            elif name == "web_fetch":
                result = self.fetch(
                    str(arguments.get("url", "")),
                    _bounded_int(arguments.get("max_chars", self.max_fetch_chars), self.max_fetch_chars, 2000, 20000),
                )
            else:
                raise ToolError(f"未対応のwebツールです: {name}")
            return json.dumps(result, ensure_ascii=False)
        except ToolError as exc:
            return json.dumps({"error": str(exc)}, ensure_ascii=False)
        except Exception as exc:
            return json.dumps({"error": f"webツールの実行に失敗しました: {exc}"}, ensure_ascii=False)

    def search(self, query: str, max_results: int = 5) -> Dict[str, Any]:
        query = query.strip()
        if not query or len(query) > 500:
            raise ToolError("検索クエリは1〜500文字で指定してください。")

        if self.brave_api_key:
            if not self.brave_api_key.isascii():
                raise ToolError(
                    "BRAVE_SEARCH_API_KEY にASCII形式のBrave APIキーを設定してください。"
                    "日本語のプレースホルダーや説明文は設定できません。"
                )
            return self._search_brave(query, max_results)
        return self._search_duckduckgo(query, max_results)

    def _search_brave(self, query: str, max_results: int) -> Dict[str, Any]:
        params: Dict[str, Any] = {
            "q": query,
            "count": max_results,
            "safesearch": self.brave_safesearch or "moderate",
            "text_decorations": "false",
        }
        if self.brave_country:
            params["country"] = self.brave_country
        if self.brave_search_lang:
            params["search_lang"] = self.brave_search_lang

        response = self._request(
            self.brave_api_url,
            params=params,
            headers={
                "Accept": "application/json",
                "X-Subscription-Token": self.brave_api_key,
            },
        )
        try:
            body = self._read_limited(response, 2_000_000)
        finally:
            response.close()

        try:
            payload = json.loads(body.decode("utf-8", errors="replace"))
        except json.JSONDecodeError as exc:
            raise ToolError("Brave Search APIの応答をJSONとして解釈できませんでした。") from exc

        raw_results = ((payload.get("web") or {}).get("results") or [])
        results = []
        for item in raw_results[:max_results]:
            if not isinstance(item, dict) or not item.get("url"):
                continue
            results.append(
                {
                    "title": str(item.get("title", "")),
                    "url": str(item["url"]),
                    "snippet": str(item.get("description") or item.get("snippet") or ""),
                }
            )
        return {"query": query, "provider": "brave", "results": results}

    def _search_duckduckgo(self, query: str, max_results: int) -> Dict[str, Any]:
        response = self._request(
            "https://html.duckduckgo.com/html/",
            params={"q": query},
        )
        try:
            body = self._read_limited(response, 2_000_000).decode("utf-8", errors="replace")
        finally:
            response.close()

        parser = _DuckDuckGoParser()
        parser.feed(body)
        results = [result for result in parser.results if result.get("url")][:max_results]
        if not results:
            raise ToolError(
                "検索プロバイダーから結果を取得できませんでした。"
                "BRAVE_SEARCH_API_KEYの設定を推奨します。"
            )
        return {"query": query, "provider": "duckduckgo", "results": results}

    def fetch(self, url: str, max_chars: Optional[int] = None) -> Dict[str, Any]:
        url = url.strip()
        max_chars = max_chars or self.max_fetch_chars
        response = self._request(url)
        try:
            body = self._read_limited(response, self.max_fetch_bytes)
            content_type = response.headers.get("content-type", "").split(";", 1)[0].lower()
            final_url = response.url
        finally:
            response.close()

        if "html" in content_type or not content_type:
            parser = _ReadableHTMLParser()
            parser.feed(body.decode("utf-8", errors="replace"))
            title = re.sub(r"\s+", " ", parser.title).strip()
            content = parser.text
        else:
            title = ""
            content = body.decode("utf-8", errors="replace")
            content = re.sub(r"\s+", " ", content).strip()

        truncated = len(content) > max_chars
        return {
            "url": final_url,
            "title": title,
            "content_type": content_type or "unknown",
            "content": content[:max_chars],
            "truncated": truncated,
        }

    def fetch_image_as_data_url(self, url: str) -> str:
        """画像を取得して、外部APIへ渡せるdata URLに変換する。"""
        url = url.strip()
        response = self._request(url)
        try:
            body = self._read_limited(response, self.max_image_bytes)
            content_type = response.headers.get("content-type", "").split(";", 1)[0].lower()
            if not content_type.startswith("image/"):
                guessed, _ = mimetypes.guess_type(urlparse(response.url).path)
                content_type = guessed or content_type
            if content_type not in {"image/jpeg", "image/png", "image/gif", "image/webp"}:
                raise ToolError("vision_analyze はJPEG/PNG/GIF/WebP画像に対応しています。")
        finally:
            response.close()

        encoded = base64.b64encode(body).decode("ascii")
        return f"data:{content_type};base64,{encoded}"

    def _request(
        self,
        url: str,
        params: Optional[Dict[str, Any]] = None,
        headers: Optional[Dict[str, str]] = None,
    ) -> "_PinnedResponse":
        current_url = url
        max_redirects = 4
        for hop in range(max_redirects):
            parsed = _validate_public_url(current_url, require_https=self.require_https)
            request_headers = {
                "User-Agent": self.user_agent,
                "Accept": "text/html,application/json,text/plain,*/*",
            }
            if headers:
                request_headers.update(headers)
            # DNS rebinding 対策: hostname を解決して「最初のグローバルIP」だけを採用。
            # urllib3 の Pool に IP を渡して接続先固定。HTTPS の SNI / Host は元ホスト名を維持。
            ip = _resolve_global_ip(parsed.hostname)
            port = parsed.port or (443 if parsed.scheme == "https" else 80)
            path = parsed.path or "/"
            if parsed.query:
                path = f"{path}?{parsed.query}"
            if hop == 0 and params:
                # 元のURLにクエリを付ける(初回のみ)
                sep = "&" if parsed.query else "?"
                path = f"{path}{sep}{urllib.parse.urlencode(params)}"

            try:
                if parsed.scheme == "https":
                    ssl_context = ssl.create_default_context()
                    ssl_context.check_hostname = True
                    ssl_context.verify_mode = ssl.CERT_REQUIRED
                    pool = urllib3.HTTPSConnectionPool(
                        host=ip,
                        port=port,
                        server_hostname=parsed.hostname,
                        ssl_context=ssl_context,
                        timeout=urllib3.Timeout(connect=5.0, read=self.timeout),
                        maxsize=1,
                        retries=False,
                        assert_hostname=parsed.hostname,
                    )
                else:
                    pool = urllib3.HTTPConnectionPool(
                        host=ip,
                        port=port,
                        timeout=urllib3.Timeout(connect=5.0, read=self.timeout),
                        maxsize=1,
                        retries=False,
                    )
                # Host ヘッダーで元ホスト名を必ず伝える(IP 直書きでも virtual host / SNI と一致)
                request_headers["Host"] = parsed.hostname
                urllib3_response = pool.urlopen(
                    "GET",
                    path,
                    headers=request_headers,
                    redirect=False,
                    preload_content=False,
                )
            except urllib3.exceptions.HTTPError as exc:
                raise ToolError(f"URLへのアクセスに失敗しました（{type(exc).__name__}）。") from exc

            status = urllib3_response.status
            location = urllib3_response.headers.get("location") if urllib3_response.headers else None
            if status in {301, 302, 303, 307, 308} and location:
                urllib3_response.release_conn()
                try:
                    pool.close()
                except Exception:
                    pass
                current_url = urljoin(current_url, location)
                continue
            if status >= 400:
                detail = f"HTTP {status}"
                urllib3_response.release_conn()
                try:
                    pool.close()
                except Exception:
                    pass
                raise ToolError(f"URLへのアクセスに失敗しました（{detail}）。")
            # 正常系: レスポンスをラップして返す(後段の _read_limited が iter_content を読む)
            return _PinnedResponse(
                raw=urllib3_response,
                pool=pool,
                url=current_url,
                pinned_ip=ip,
            )

        raise ToolError("リダイレクトが多すぎます。")

    @staticmethod
    def _read_limited(response: "_PinnedResponse", limit: int) -> bytes:
        content_length_header = response.headers.get("content-length")
        if content_length_header and content_length_header.isdigit() and int(content_length_header) > limit:
            raise ToolError(f"取得データが大きすぎます（上限 {limit} bytes）。")

        chunks: List[bytes] = []
        total = 0
        try:
            for chunk in response.raw.stream(64 * 1024, decode_content=True):
                if not chunk:
                    continue
                total += len(chunk)
                if total > limit:
                    raise ToolError(f"取得データが大きすぎます（上限 {limit} bytes）。")
                chunks.append(chunk)
        finally:
            response.raw.release_conn()
        return b"".join(chunks)


def _validate_public_url(url: str, require_https: bool = False) -> "urllib.parse.ParseResult":
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ToolError("http または https のURLだけ取得できます。")
    if require_https and parsed.scheme != "https":
        raise ToolError("HTTPSのURLだけ取得できます。")
    if parsed.username or parsed.password:
        raise ToolError("認証情報を含むURLは取得できません。")
    return parsed


def _is_public_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    """プライベート/ループバック/リンクローカル/マルチキャスト等を除外。"""
    return (
        ip.is_global
        and not ip.is_private
        and not ip.is_loopback
        and not ip.is_link_local
        and not ip.is_multicast
        and not ip.is_reserved
        and not ip.is_unspecified
    )


def _resolve_global_ip(hostname: str) -> str:
    """ホスト名を解決し、最初に得られた『公開IP』だけを文字列で返す。

    DNS rebinding 対策: 接続に使うIPを固定し、後のリクエストが別のIPに
    名前解決し直しても到達先が変わらないようにする。
    """
    # 既にIPリテラルならそのまま返す(チェック付き)
    try:
        ip_obj = ipaddress.ip_address(hostname)
        if not _is_public_ip(ip_obj):
            raise ToolError("ローカル・プライベートネットワークのURLは取得できません。")
        return ip_obj.compressed
    except ValueError:
        pass

    try:
        infos = socket.getaddrinfo(hostname, None, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise ToolError(f"ホスト名を解決できません: {hostname}") from exc

    candidates: List[str] = []
    for info in infos:
        sockaddr = info[4]
        if not sockaddr:
            continue
        ip_str = sockaddr[0]
        try:
            ip_obj = ipaddress.ip_address(ip_str)
        except ValueError:
            continue
        if _is_public_ip(ip_obj):
            candidates.append(ip_obj.compressed)

    if not candidates:
        raise ToolError(
            "ローカル・プライベートネットワークのURLは取得できません。"
        )
    # 最初に出てきた公開IPを採用。決定的(deterministic)な順序 = getaddrinfo の順。
    # rebinding 攻撃者は getaddrinfo を途中で書き換える可能性があるが、
    # この関数を抜けた瞬間にIPを文字列として固定し、以後一切再解決しないため無害化される。
    return candidates[0]


def _pin_url(parsed: "urllib.parse.ParseResult", ip: str) -> str:
    """URL のホスト部だけをIPに差し替える(SNI は呼び出し側で別途 host を指定)。"""
    port = parsed.port
    if port is None:
        netloc = ip
    else:
        # IPv6 は brackets で囲む必要がある
        netloc = f"[{ip}]:{port}" if ":" in ip else f"{ip}:{port}"
    return urllib.parse.urlunparse(parsed._replace(netloc=netloc))


class _PinnedResponse:
    """urllib3 の HTTPResponse を requests 風に包む薄いラッパー。"""

    def __init__(self, raw, pool, url: str, pinned_ip: str) -> None:
        self.raw = raw
        self._pool = pool
        self.url = url
        self.pinned_ip = pinned_ip
        # urllib3 の HTTPResponse.headers は HTTPHeaderDict、.get で値を返す
        self.headers = raw.headers

    def close(self) -> None:
        try:
            self.raw.release_conn()
        finally:
            try:
                self._pool.close()
            except Exception:
                pass


def _bounded_int(value: Any, default: int, minimum: int, maximum: Optional[int] = None) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        parsed = default
    if maximum is None:
        maximum = parsed
    return max(minimum, min(parsed, maximum))


def _bounded_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    text = str(value).strip().lower()
    return text in {"1", "true", "yes", "on"}


def _bounded_float(value: Any, minimum: float, maximum: float) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        parsed = minimum
    return max(minimum, min(parsed, maximum))

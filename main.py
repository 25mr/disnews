#!/usr/bin/env python3
import json
import logging
import os
import random
import re
import sys
import time
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from html import escape as html_escape
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urljoin, urlsplit

import requests
from bs4 import BeautifulSoup, NavigableString, Tag

BASE_URL = "https://disroot.org"
BLOG_URL = "https://disroot.org/blog"
OPENROUTER_API_URL = "https://openrouter.ai/api/v1/chat/completions"
OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL", "openrouter/free").strip()   # 可通过环境变量 OPENROUTER_MODEL 覆盖
OPENROUTER_HTTP_REFERER = os.getenv("OPENROUTER_HTTP_REFERER", "https://disroot.org").strip()
OPENROUTER_APP_TITLE = os.getenv("OPENROUTER_APP_TITLE", "disroot").strip()
MAILEROO_API_URL = "https://smtp.maileroo.com/api/v2/emails"

DIRECT_TRANSLATE_LIMIT = 6000
CHUNK_TARGET = 15000
TRANSLATION_RETRIES = 5
CHUNK_PAUSE_SECONDS = 15

TITLE_MAX_TOKENS = 512
BODY_MAX_TOKENS = 30000

# 用于判断翻译是否明显被截断
TRANSLATION_MIN_RATIO = 0.45

TZ_BJ = timezone(timedelta(hours=8))

ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
DOCS_DIR = ROOT_DIR / "docs"
HISTORY_FILE = DATA_DIR / "articles.json"
PAGE_FILE = DOCS_DIR / "index.html"

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/124.0 Safari/537.36 DisNewsBot/1.0"
)

UNWANTED_TAGS = [
    "script", "style", "noscript", "iframe", "object", "embed",
    "form", "button", "input", "svg", "video", "audio", "source",
    "canvas"
]

BLOCK_TAGS = {
    "p", "div", "section", "article", "blockquote", "pre",
    "ul", "ol", "li", "table", "thead", "tbody", "tr", "td",
    "th", "figure", "figcaption", "hr",
    "h1", "h2", "h3", "h4", "h5", "h6",
}


class BeijingFormatter(logging.Formatter):
    def formatTime(self, record, datefmt=None):
        dt = datetime.fromtimestamp(record.created, tz=TZ_BJ)
        return dt.strftime(datefmt or "%Y-%m-%d %H:%M:%S")


logger = logging.getLogger("disnews")
logger.setLevel(logging.INFO)
_handler = logging.StreamHandler()
_handler.setFormatter(BeijingFormatter("%(asctime)s [%(levelname)s] %(message)s", "%Y-%m-%d %H:%M:%S"))
logger.handlers.clear()
logger.addHandler(_handler)


class NonRetryableTranslationError(Exception):
    pass


def bj_now() -> datetime:
    return datetime.now(TZ_BJ)


def bj_date_str() -> str:
    return bj_now().strftime("%Y-%m-%d")


def bj_datetime_str() -> str:
    return bj_now().strftime("%Y-%m-%d %H:%M")


def ensure_dirs() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_DIR.mkdir(parents=True, exist_ok=True)


def load_state() -> dict:
    if not HISTORY_FILE.exists():
        return {"updated_at": "", "records": []}

    try:
        data = json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
        if isinstance(data, list):
            return {"updated_at": "", "records": data}
        if isinstance(data, dict):
            return {
                "updated_at": data.get("updated_at", ""),
                "records": data.get("records", []),
            }
    except Exception as exc:
        logger.warning("Failed to load history file, start fresh: %s", exc)

    return {"updated_at": "", "records": []}


def save_state(state: dict) -> None:
    HISTORY_FILE.write_text(
        json.dumps(state, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def write_page(html: str) -> None:
    PAGE_FILE.write_text(html, encoding="utf-8")


def append_style(existing: str | None, new_style: str) -> str:
    existing = (existing or "").strip()
    new_style = (new_style or "").strip()
    if existing and not existing.endswith(";"):
        existing += ";"
    if new_style and not new_style.endswith(";"):
        new_style += ";"
    if existing:
        return existing + new_style
    return new_style


def strip_code_fences(text: str) -> str:
    if not text:
        return ""
    text = text.strip()
    text = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    return text.strip()


def parse_retry_after(value: str | None) -> float | None:
    if not value:
        return None
    value = value.strip()
    try:
        return max(0.0, float(value))
    except Exception:
        pass
    try:
        dt = parsedate_to_datetime(value)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        wait = (dt - datetime.now(timezone.utc)).total_seconds()
        return max(0.0, wait)
    except Exception:
        return None


def backoff_seconds(attempt: int) -> float:
    # 指数退避 + 抖动
    base = 2 ** (attempt - 1)
    jitter = random.uniform(0.5, 1.5)
    return min(60.0, base + jitter)


def make_session() -> requests.Session:
    s = requests.Session()
    s.headers.update({"User-Agent": USER_AGENT})
    return s


def safe_get(session: requests.Session, url: str, timeout: int = 30) -> requests.Response:
    resp = session.get(url, timeout=timeout)
    resp.raise_for_status()
    return resp


def get_latest_article_url(session: requests.Session) -> str:
    logger.info("Fetching homepage: %s", BLOG_URL)
    resp = safe_get(session, BLOG_URL, timeout=30)
    soup = BeautifulSoup(resp.text, "lxml")

    first_post = soup.select_one("div.posts div.post") or soup.select_one("div.post")
    if not first_post:
        raise ValueError("No post block found on homepage")

    link = (
        first_post.select_one("h2.post-title a[href]")
        or first_post.select_one(".post-bubbles a[href]")
        or first_post.select_one("a[href^='/blog/']")
    )
    if not link:
        raise ValueError("No article link found on homepage")

    href = link.get("href", "").strip()
    if not href:
        raise ValueError("Empty article href")

    return urljoin(BASE_URL, href)


def sanitize_img_tag(img: Tag, base_url: str = BASE_URL) -> None:
    src = img.get("src") or img.get("data-src") or img.get("data-original")
    if src:
        img["src"] = urljoin(base_url, src.strip())

    # 移除所有可能导致撑破屏幕的属性
    for attr in [
        "srcset", "sizes", "width", "height",
        "loading", "decoding", "data-src", "data-original",
        "style"
    ]:
        img.attrs.pop(attr, None)

    # 强制响应式显示
    img["style"] = (
        "display:block !important;"
        "width:100% !important;"
        "max-width:100% !important;"
        "height:auto !important;"
        "margin:12px auto !important;"
        "border:0 !important;"
        "outline:none !important;"
        "box-sizing:border-box !important;"
    )
    img["border"] = "0"
    img["align"] = "center"


def clean_article_html(fragment_html: str, base_url: str) -> str:
    soup = BeautifulSoup(fragment_html, "lxml")

    for tag in soup.find_all(UNWANTED_TAGS):
        tag.decompose()

    for a in soup.find_all("a"):
        href = a.get("href")
        if href:
            a["href"] = urljoin(base_url, href.strip())

    for img in soup.find_all("img"):
        sanitize_img_tag(img, base_url)

    # 也清理 picture/source 的 srcset，避免某些客户端选中超大图
    for source in soup.find_all("source"):
        for attr in ["srcset", "sizes", "width", "height"]:
            source.attrs.pop(attr, None)

    return "".join(str(x) for x in soup.contents).strip()


def fetch_article(session: requests.Session, article_url: str) -> dict:
    logger.info("Fetching article: %s", article_url)
    resp = safe_get(session, article_url, timeout=30)
    soup = BeautifulSoup(resp.text, "lxml")

    title_node = soup.select_one("h2.post-title") or soup.select_one("h1.post-title") or soup.select_one("h1")
    date_node = soup.select_one(".post-meta .post-date") or soup.select_one(".post-date")
    content_node = soup.select_one(".post-content")

    if not title_node:
        raise ValueError("Article title not found")
    if not content_node:
        raise ValueError("Article content not found")

    title = title_node.get_text(" ", strip=True)
    published_date = date_node.get_text(" ", strip=True) if date_node else ""
    content_html = clean_article_html(content_node.decode_contents(), BASE_URL)

    return {
        "url": article_url,
        "title": title,
        "published_date": published_date,
        "content_html": content_html,
    }


def html_text_length(html_fragment: str) -> int:
    soup = BeautifulSoup(html_fragment, "lxml")
    return len(soup.get_text(" ", strip=True))


def split_plain_text(text: str, max_chars: int) -> list[str]:
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []

    if len(text) <= max_chars:
        return [text]

    # 优先按中英文句末切分
    sentences = re.split(r"(?<=[。！？.!?])\s+", text)
    if len(sentences) == 1:
        # 再按单词
        import textwrap
        sentences = textwrap.wrap(
            text,
            width=max_chars,
            break_long_words=False,
            break_on_hyphens=False,
        )

    chunks = []
    current = ""
    for s in sentences:
        s = s.strip()
        if not s:
            continue
        candidate = f"{current} {s}".strip() if current else s
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                chunks.append(current)
            if len(s) <= max_chars:
                current = s
            else:
                # 再强制切块
                for i in range(0, len(s), max_chars):
                    part = s[i:i + max_chars].strip()
                    if part:
                        chunks.append(part)
                current = ""
    if current:
        chunks.append(current)
    return chunks


def attrs_to_str(attrs: dict) -> str:
    if not attrs:
        return ""
    parts = []
    for k, v in attrs.items():
        if v is None:
            continue
        if isinstance(v, (list, tuple)):
            v = " ".join(str(x) for x in v)
        parts.append(f'{k}="{html_escape(str(v), quote=True)}"')
    return (" " + " ".join(parts)) if parts else ""


def wrap_tag(tag_name: str, attrs: dict, inner_html: str) -> str:
    return f"<{tag_name}{attrs_to_str(attrs)}>{inner_html}</{tag_name}>"


def split_node_to_units(node, max_chars: int) -> list[str]:
    if isinstance(node, NavigableString):
        text = str(node)
        return [text] if text.strip() else []

    if not isinstance(node, Tag):
        return []

    if node.name in UNWANTED_TAGS:
        return []

    html = str(node)
    if html_text_length(html) <= max_chars:
        return [html]

    # 对 ul/ol 做更稳妥的分组
    if node.name in {"ul", "ol"}:
        items = [str(li) for li in node.find_all("li", recursive=False)]
        if not items:
            return [html]
        groups = []
        current = []
        current_len = 0
        for item in items:
            item_len = html_text_length(item)
            if current and current_len + item_len > max_chars:
                groups.append(wrap_tag(node.name, node.attrs, "".join(current)))
                current = [item]
                current_len = item_len
            else:
                current.append(item)
                current_len += item_len
        if current:
            groups.append(wrap_tag(node.name, node.attrs, "".join(current)))
        return groups

    # 其他块级容器：尽量按子节点拆分
    child_tags = [c for c in node.children if isinstance(c, Tag)]
    if child_tags:
        units = []
        for child in node.children:
            units.extend(split_node_to_units(child, max_chars))
        return units if units else [html]

    # 纯文本块：拆成多个同标签块
    text = node.get_text(" ", strip=True)
    if not text:
        return [html]
    if len(text) <= max_chars:
        return [html]
    segments = split_plain_text(text, max_chars)
    if len(segments) <= 1:
        return [html]
    return [wrap_tag(node.name, node.attrs, html_escape(seg)) for seg in segments]


def split_html_for_translation(html_fragment: str, max_chars: int) -> list[str]:
    soup = BeautifulSoup(html_fragment, "lxml")
    root = soup.body if soup.body else soup
    units = []

    for child in root.contents:
        units.extend(split_node_to_units(child, max_chars))

    chunks = []
    current = []
    current_len = 0

    for unit in units:
        unit_len = html_text_length(unit)
        if unit_len > max_chars:
            if current:
                chunks.append("".join(current))
                current = []
                current_len = 0
            chunks.append(unit)
            continue

        if current and current_len + unit_len > max_chars:
            chunks.append("".join(current))
            current = [unit]
            current_len = unit_len
        else:
            current.append(unit)
            current_len += unit_len

    if current:
        chunks.append("".join(current))

    return [c for c in chunks if c.strip()]


def normalize_translated_fragment(text: str) -> str:
    text = strip_code_fences(text)
    soup = BeautifulSoup(text, "lxml")
    if soup.body:
        text = "".join(str(x) for x in soup.body.contents)
    elif soup.html and soup.html.body:
        text = "".join(str(x) for x in soup.html.body.contents)
    else:
        text = "".join(str(x) for x in soup.contents) if soup.contents else text
    return text.strip()


def normalize_plain_translation(text: str) -> str:
    text = strip_code_fences(text)
    soup = BeautifulSoup(text, "lxml")
    cleaned = soup.get_text(" ", strip=True)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" \t\r\n\"“”'`")
    return cleaned


TITLE_PRESERVE_PATTERNS = [
    r"\b\d{1,2}\.\d{1,2}\b",      # 26.04 / 1.2 这种格式
    r"\b\d+(?:\.\d+)+\b",         # 1.2.3 / 2026.04 这类版本号
    r"\b\d{4}-\d{2}-\d{2}\b",     # 2026-04-12 这种日期
]

def mask_preserved_tokens(text: str) -> tuple[str, list[tuple[str, str]]]:
    """
    把需要原样保留的 token 替换成占位符，避免模型擅自翻译。
    """
    mapping: list[tuple[str, str]] = []

    def repl(match):
        token = f"__DISNEWS_KEEP_{len(mapping)}__"
        mapping.append((token, match.group(0)))
        return token

    masked = text
    for pattern in TITLE_PRESERVE_PATTERNS:
        masked = re.sub(pattern, repl, masked)

    return masked, mapping


def unmask_preserved_tokens(text: str, mapping: list[tuple[str, str]]) -> str:
    """
    把占位符还原回原始内容。
    """
    restored = text
    for token, original in mapping:
        restored = restored.replace(token, original)
    return restored


def build_openrouter_headers() -> dict:
    api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY is missing")
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    # 可选头部，用于 OpenRouter 应用归属统计
    if OPENROUTER_HTTP_REFERER:
        headers["HTTP-Referer"] = OPENROUTER_HTTP_REFERER
    if OPENROUTER_APP_TITLE:
        headers["X-OpenRouter-Title"] = OPENROUTER_APP_TITLE
    return headers


def call_openrouter(messages: list[dict], max_tokens: int = 4096) -> str:
    headers = build_openrouter_headers()
    payload = {
        "model": OPENROUTER_MODEL,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 1.0,
        "reasoning": {"enabled": False},
        "stream": False,
    }
    last_error = None
    for attempt in range(1, TRANSLATION_RETRIES + 1):
        try:
            resp = requests.post(OPENROUTER_API_URL, headers=headers, json=payload, timeout=120)
        except requests.RequestException as exc:
            last_error = exc
            if attempt >= TRANSLATION_RETRIES:
                raise
            wait = backoff_seconds(attempt)
            logger.warning("OpenRouter request error (attempt %s/%s), retry in %.1fs: %s", attempt, TRANSLATION_RETRIES, wait, exc)
            time.sleep(wait)
            continue

        # 400 参数错误 / 401 密钥无效 / 402 余额或额度不足 / 403 权限或内容审核拦截：不可重试
        if resp.status_code in (400, 401, 402, 403):
            raise NonRetryableTranslationError(
                f"OpenRouter non-retryable error {resp.status_code}: {resp.text[:500]}"
            )

        # 429 限流：优先遵守 Retry-After
        if resp.status_code == 429:
            last_error = RuntimeError(f"HTTP 429: {resp.text[:500]}")
            if attempt >= TRANSLATION_RETRIES:
                raise last_error
            retry_after = parse_retry_after(resp.headers.get("Retry-After"))
            wait = retry_after if retry_after is not None else backoff_seconds(attempt)
            logger.warning("OpenRouter rate limited (attempt %s/%s), retry in %.1fs", attempt, TRANSLATION_RETRIES, wait)
            time.sleep(wait)
            continue

        # 5xx（含 502 模型临时不可用、503 无可用 provider）、408、409：可重试
        if resp.status_code >= 500 or resp.status_code in (408, 409):
            last_error = RuntimeError(f"HTTP {resp.status_code}: {resp.text[:500]}")
            if attempt >= TRANSLATION_RETRIES:
                raise last_error
            wait = backoff_seconds(attempt)
            logger.warning("OpenRouter retryable HTTP error (attempt %s/%s), retry in %.1fs: %s", attempt, TRANSLATION_RETRIES, wait, resp.status_code)
            time.sleep(wait)
            continue

        try:
            resp.raise_for_status()
            data = resp.json()
            logger.info("OpenRouter served model: %s, provider: %s", data.get("model"), data.get("provider"))
            # OpenRouter 可能在 HTTP 200 的响应体中返回 error 字段
            if not data.get("choices") and data.get("error"):
                raise RuntimeError(f"OpenRouter error in response body: {data['error']}")
            content = data["choices"][0]["message"]["content"]
            if not content:
                raise RuntimeError("Empty OpenRouter response content")
            return content.strip()
        except Exception as exc:
            last_error = exc
            if attempt >= TRANSLATION_RETRIES:
                raise
            wait = backoff_seconds(attempt)
            logger.warning("OpenRouter response parse error (attempt %s/%s), retry in %.1fs: %s", attempt, TRANSLATION_RETRIES, wait, exc)
            time.sleep(wait)

    raise RuntimeError(f"OpenRouter translation failed: {last_error}")


def translate_title_to_zh(title: str) -> str:
    masked_title, mapping = mask_preserved_tokens(title)

    prompt = (
        "请将下面的标题翻译成简体中文。\n"
        "要求：\n"
        "1. 只输出译文，不要解释。\n"
        "2. 保留专有名词、数字、日期、版本号、URL。\n"
        "3. 不要翻译以下占位符，它们必须原样保留：\n"
        f"{', '.join(token for token, _ in mapping) if mapping else '无'}\n"
        "4. 不要添加 Markdown。\n\n"
        f"{masked_title}"
    )

    result = call_openrouter(
        [
            {"role": "system", "content": "你是专业翻译器，只输出准确的简体中文译文。"},
            {"role": "user", "content": prompt},
        ],
        max_tokens=TITLE_MAX_TOKENS,
    )

    cleaned = normalize_plain_translation(result)
    cleaned = unmask_preserved_tokens(cleaned, mapping)
    return cleaned or title


def html_plain_len(fragment: str) -> int:
    return len(BeautifulSoup(fragment, "lxml").get_text(" ", strip=True))


def translation_looks_truncated(src_fragment: str, translated_fragment: str) -> bool:
    src_len = html_plain_len(src_fragment)
    dst_len = html_plain_len(translated_fragment)

    # 太短的块不做判断
    if src_len < 1800:
        return False

    # 输出长度明显过短，认为可能被截断
    if dst_len < max(500, int(src_len * TRANSLATION_MIN_RATIO)):
        return True

    # 末尾不像完整句子，也视为可疑
    dst_text = BeautifulSoup(translated_fragment, "lxml").get_text(" ", strip=True)
    if src_len >= 2500 and dst_text and not re.search(r"[。！？.!?】）)\]”\"'…]$", dst_text):
        return True

    return False


def translate_html_fragment_once(fragment_html: str) -> str:
    prompt = (
        "请将下面的 HTML 片段翻译成简体中文。\n"
        "要求：\n"
        "1. 保留所有 HTML 标签、属性、链接和图片。\n"
        "2. 不要翻译 URL。\n"
        "3. 不要删除或新增标签，不要修改标签结构。\n"
        "4. 不要输出解释、注释、Markdown 或代码块。\n"
        "5. 不要省略任何内容。\n"
        "6. 输出必须是可直接嵌入邮件的 HTML 片段。\n\n"
        f"{fragment_html}"
    )

    result = call_openrouter(
        [
            {"role": "system", "content": "你是专业 HTML 翻译器，只输出翻译后的 HTML 片段。"},
            {"role": "user", "content": prompt},
        ],
        max_tokens=BODY_MAX_TOKENS,
    )
    return normalize_translated_fragment(result)


def translate_html_to_zh(html_fragment: str, chunk_target: int = CHUNK_TARGET) -> str:
    text_len = html_plain_len(html_fragment)

    # 小于 6000，直接翻译
    if text_len < DIRECT_TRANSLATE_LIMIT:
        return translate_html_fragment_once(html_fragment)

    # 长文本：按块级 HTML 边界拆分
    chunks = split_html_for_translation(html_fragment, chunk_target)
    if not chunks:
        return ""

    translated_chunks = []

    for idx, chunk in enumerate(chunks, start=1):
        chunk_len = html_plain_len(chunk)
        logger.info("Translating chunk %s/%s (%s chars)", idx, len(chunks), chunk_len)

        translated_chunk = translate_html_fragment_once(chunk)

        # 如果结果疑似被截断，自动再拆小重试
        if translation_looks_truncated(chunk, translated_chunk) and chunk_len > 1800:
            logger.warning("Chunk looks truncated, retry with smaller split")

            subchunks = split_html_for_translation(chunk, max(3000, chunk_target // 2))
            sub_results = []

            for sidx, sub in enumerate(subchunks, start=1):
                sub_len = html_plain_len(sub)
                logger.info("Retry translating subchunk %s/%s (%s chars)", sidx, len(subchunks), sub_len)
                sub_results.append(translate_html_fragment_once(sub))
                if sidx != len(subchunks):
                    time.sleep(CHUNK_PAUSE_SECONDS)

            translated_chunk = "\n".join(sub_results).strip()

        translated_chunks.append(translated_chunk)

        # 最后一块不需要暂停
        if idx != len(chunks):
            time.sleep(CHUNK_PAUSE_SECONDS)

    return "\n".join(translated_chunks).strip()


def _safe_url(value: str | None) -> str:
    if not value:
        return ""
    candidate = str(value).strip()
    if not candidate or any(ord(char) < 32 for char in candidate):
        return ""
    try:
        parsed = urlsplit(candidate)
    except ValueError:
        return ""
    scheme = parsed.scheme.lower()
    if scheme not in {"http", "https", "mailto"}:
        return ""
    if scheme in {"http", "https"} and not parsed.netloc:
        return ""
    if scheme == "mailto" and not parsed.path:
        return ""
    return candidate


_FRAGMENT_STYLES = {
    "p": "margin:0 0 12px;font-family:Arial,Helvetica,sans-serif;font-size:14px;line-height:1.7;color:{color};",
    "strong": "font-weight:700;",
    "b": "font-weight:700;",
    "em": "font-style:italic;",
    "i": "font-style:italic;",
    "ul": "margin:0 0 14px;padding-left:22px;color:{color};",
    "ol": "margin:0 0 14px;padding-left:22px;color:{color};",
    "li": "margin:0 0 6px;font-family:Arial,Helvetica,sans-serif;font-size:14px;line-height:1.65;color:{color};",
    "blockquote": "margin:14px 0;padding:10px 0 10px 15px;border-left:3px solid #A9B5A5;font-family:Georgia,serif;font-size:15px;line-height:1.65;color:#4B584C;",
    "h2": "margin:18px 0 10px;font-family:Georgia,serif;font-size:19px;line-height:1.4;color:#182018;",
    "h3": "margin:16px 0 9px;font-family:Arial,Helvetica,sans-serif;font-size:15px;line-height:1.5;color:#263126;",
    "code": "font-family:Courier New,monospace;font-size:12px;background:#F0F2EC;padding:1px 3px;",
}
_DROP_WITH_CONTENT = {"script", "style", "iframe", "object", "embed", "svg", "math", "form", "video", "audio"}
_DROP_VOID = {"img", "input", "link", "meta", "source", "track", "canvas"}


class _EmailFragmentParser(HTMLParser):
    """Allowlist renderer: no executable markup, attributes or remote images survive."""

    def __init__(self, color: str):
        super().__init__(convert_charrefs=True)
        self.color = color
        self.parts: list[str] = []
        self.open_tags: list[str] = []
        self.drop_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        if self.drop_depth:
            if tag in _DROP_WITH_CONTENT:
                self.drop_depth += 1
            return
        if tag in _DROP_WITH_CONTENT:
            self.drop_depth = 1
            return
        if tag in _DROP_VOID:
            return
        if tag == "br":
            self.parts.append("<br>")
            return
        if tag not in _FRAGMENT_STYLES and tag != "a":
            return
        if tag == "a":
            href = _safe_url(dict(attrs).get("href"))
            if not href:
                return
            self.parts.append(
                '<a href="' + html_escape(href, quote=True) + '" '
                'style="color:#175CD3;text-decoration:underline;word-break:break-word;overflow-wrap:anywhere;">'
            )
        else:
            style = _FRAGMENT_STYLES[tag].format(color=self.color)
            self.parts.append(f'<{tag} style="{style}">')
        self.open_tags.append(tag)

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.handle_starttag(tag, attrs)
        if tag.lower() != "br":
            self.handle_endtag(tag)

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if self.drop_depth:
            if tag in _DROP_WITH_CONTENT:
                self.drop_depth -= 1
            return
        if tag not in self.open_tags:
            return
        while self.open_tags:
            open_tag = self.open_tags.pop()
            self.parts.append(f"</{open_tag}>")
            if open_tag == tag:
                break

    def handle_data(self, data: str) -> None:
        if not self.drop_depth:
            self.parts.append(html_escape(data, quote=False))

    def rendered(self) -> str:
        self.close()
        while self.open_tags:
            self.parts.append(f"</{self.open_tags.pop()}>")
        return "".join(self.parts).strip()


def style_email_fragment(body_html: str, color: str) -> str:
    safe_color = color if re.fullmatch(r"#[0-9A-Fa-f]{6}", color or "") else "#273128"
    parser = _EmailFragmentParser(safe_color)
    parser.feed(body_html or "")
    return parser.rendered()


class _PlainTextParser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.drop_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        if self.drop_depth:
            if tag in _DROP_WITH_CONTENT:
                self.drop_depth += 1
            return
        if tag in _DROP_WITH_CONTENT:
            self.drop_depth = 1
            return
        if tag == "br":
            self.parts.append("\n")
        elif tag == "li":
            self.parts.append("\n- ")
        elif tag in {"p", "div", "section", "article", "h1", "h2", "h3", "blockquote"}:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if self.drop_depth:
            if tag in _DROP_WITH_CONTENT:
                self.drop_depth -= 1
            return
        if tag in {"p", "div", "section", "article", "h1", "h2", "h3", "blockquote", "li"}:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self.drop_depth:
            self.parts.append(data)


def text_from_html(value: str) -> str:
    parser = _PlainTextParser()
    parser.feed(value or "")
    parser.close()
    text = "".join(parser.parts)
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def build_section_html(label: str, title: str, url: str, published_date: str, body_html: str, color: str) -> str:
    safe_label = html_escape(label or "")
    safe_title = html_escape(title or "")
    safe_date = html_escape(published_date or "Unknown")
    safe_href = _safe_url(url)
    if safe_href:
        source = (
            '<a href="' + html_escape(safe_href, quote=True) + '" '
            'style="color:#175CD3;text-decoration:underline;word-break:break-word;overflow-wrap:anywhere;">'
            + html_escape(url or "") + "</a>"
        )
    else:
        source = '<span style="color:#667085;">No valid source URL supplied</span>'
    styled_body = style_email_fragment(body_html or "", color)
    return f"""
    <table role="presentation" width="100%" cellpadding="0" cellspacing="0" border="0" style="border-collapse:collapse;margin:0 0 22px;">
      <tr><td style="padding:0 0 9px;font-family:Courier New,monospace;font-size:10px;line-height:15px;font-weight:700;letter-spacing:1.2px;color:#3D4940;">{safe_label}</td></tr>
      <tr><td style="background:#FFFFFF;border:1px solid #D8DDD5;padding:22px 20px;">
        <div style="width:30px;height:3px;background:{DISNEWS_ACCENT};font-size:0;line-height:0;margin:0 0 17px;">&nbsp;</div>
        <div style="font-family:Georgia,Times New Roman,serif;font-size:22px;line-height:30px;font-weight:700;color:#121813;word-break:break-word;overflow-wrap:anywhere;">{safe_title}</div>
        <div style="padding:13px 0 15px;font-family:Courier New,monospace;font-size:10px;line-height:17px;color:#66736A;">PUBLISHED / {safe_date}</div>
        <div style="padding:0 0 17px;font-family:Arial,Helvetica,sans-serif;font-size:12px;line-height:19px;word-break:break-word;overflow-wrap:anywhere;">SOURCE / {source}</div>
        <div style="border-top:1px solid #E5E9E2;padding-top:17px;font-family:Arial,Helvetica,sans-serif;font-size:14px;line-height:1.7;color:#273128;word-break:break-word;overflow-wrap:anywhere;">{styled_body}</div>
      </td></tr>
    </table>
    """.strip()


def build_no_article_section() -> str:
    return f"""
    <table role="presentation" width="100%" cellpadding="0" cellspacing="0" border="0" style="border-collapse:collapse;margin:0 0 22px;">
      <tr><td style="background:#FFFFFF;border:1px solid #D8DDD5;padding:30px 22px;text-align:center;">
        <div style="font-family:Courier New,monospace;font-size:10px;line-height:15px;letter-spacing:1.5px;color:#66736A;">NO ARTICLES TODAY</div>
        <div style="padding:12px 0 4px;font-family:Georgia,Times New Roman,serif;font-size:25px;line-height:33px;color:#121813;">The network is quiet.</div>
        <div style="width:34px;height:3px;background:{DISNEWS_ACCENT};margin:16px auto 0;font-size:0;line-height:0;">&nbsp;</div>
      </td></tr>
    </table>
    """.strip()


DISNEWS_BRAND = "DisNews"
DISNEWS_NODE = "Independent node / UTC+8"
DISNEWS_ACCENT = "#D7FF72"


def build_email_header(subject_date: str) -> str:
    safe_date = html_escape(subject_date or "")
    safe_brand = html_escape(DISNEWS_BRAND)
    safe_node = html_escape(DISNEWS_NODE)
    return f"""
    <tr><td style="background-color:#101512;">
      <table role="presentation" width="100%" cellpadding="0" cellspacing="0" border="0" style="border-collapse:collapse;">
        <tr>
          <td style="padding:13px 24px;border-bottom:1px solid #303A33;font-family:Courier New,monospace;font-size:10px;line-height:16px;letter-spacing:1.5px;color:{DISNEWS_ACCENT};">OPEN DISPATCH / FREE TO FORK</td>
          <td align="right" style="padding:13px 24px;border-bottom:1px solid #303A33;font-family:Courier New,monospace;font-size:10px;line-height:16px;color:#AAB5AC;">{safe_date}</td>
        </tr>
      </table>
      <table role="presentation" width="100%" cellpadding="0" cellspacing="0" border="0" style="border-collapse:collapse;">
        <tr>
          <td style="padding:26px 24px 20px;font-family:Arial,Helvetica,sans-serif;font-size:35px;line-height:38px;font-weight:800;letter-spacing:-1.8px;color:#FFFFFF;">{safe_brand}<span style="color:{DISNEWS_ACCENT};">/</span></td>
          <td align="right" style="padding:26px 24px 20px;font-family:Courier New,monospace;font-size:9px;line-height:15px;letter-spacing:1px;color:{DISNEWS_ACCENT};">MANY NODES<br>ONE PROTOCOL</td>
        </tr>
      </table>
      <div style="padding:0 24px 24px;font-family:Georgia,Times New Roman,serif;font-size:21px;line-height:29px;color:#F1F4ED;">Free to read. Private by default.<br><span style="color:{DISNEWS_ACCENT};">No center required.</span></div>
      <div style="padding:0 24px 20px;font-family:Courier New,monospace;font-size:9px;line-height:15px;letter-spacing:1px;color:#AAB5AC;">FREEDOM / PRIVACY / FEDERATION / DECENTRALIZATION</div>
      <div style="padding:11px 24px;border-top:1px solid #303A33;font-family:Courier New,monospace;font-size:9px;line-height:14px;color:#89958C;">{safe_node}</div>
    </td></tr>
    """.strip()


def build_email_footer(updated_at: str) -> str:
    safe_date = html_escape(updated_at or "")
    safe_brand = html_escape(DISNEWS_BRAND)
    safe_node = html_escape(DISNEWS_NODE)
    unsubscribe = ""
    return f"""
    <tr><td style="background-color:#101512;border-top:4px solid {DISNEWS_ACCENT};">
      <div style="padding:23px 24px 20px;font-family:Arial,Helvetica,sans-serif;font-size:20px;line-height:26px;font-weight:800;color:#FFFFFF;">{safe_brand}<span style="color:{DISNEWS_ACCENT};">/</span></div>
      <div style="padding:0 24px 23px;font-family:Georgia,Times New Roman,serif;font-size:20px;line-height:28px;color:#E5EAE3;">One node. Many possible homes.<br><span style="color:{DISNEWS_ACCENT};">No single point of control.</span></div>

      <div style="margin:20px 24px 0;border:1px solid #3B473E;padding:15px 16px;font-family:Arial,Helvetica,sans-serif;font-size:12px;line-height:19px;color:#D2D9D3;"><span style="font-family:Courier New,monospace;color:{DISNEWS_ACCENT};">[0] PRIVATE BY CONSTRUCTION</span><br>No tracking pixels. Nothing loads until you choose a link.</div>
      <div style="margin:0 24px;border-top:1px solid #303A33;padding:16px 0 6px;font-family:Courier New,monospace;font-size:9px;line-height:16px;color:#89958C;">{safe_node}<br>UPDATED / {safe_date} UTC+8</div>
      <div style="padding:8px 24px 23px;font-family:Arial,Helvetica,sans-serif;font-size:11px;line-height:18px;color:#AAB5AC;">Also available as plain text{unsubscribe}</div>
    </td></tr>
    """.strip()


def build_email_html(subject_date: str, article: dict | None, translated_title: str | None, translated_body_html: str | None) -> str:
    updated_at = bj_now().strftime("%Y-%m-%d %H:%M")
    if not article:
        content_block = build_no_article_section()
    else:
        content_block = build_section_html(
            "01 / ENGLISH SOURCE", article["title"], article["url"],
            article["published_date"], article["content_html"], "#273128"
        )
        if translated_body_html:
            content_block += build_section_html(
                "02 / 中文翻译", translated_title or article["title"], article["url"],
                article["published_date"], translated_body_html, "#273128"
            )
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1.0"><title>{html_escape(DISNEWS_BRAND)} / {html_escape(subject_date)}</title></head>
<body style="Margin:0;padding:0;background-color:#EEF0EA;-webkit-text-size-adjust:100%;-ms-text-size-adjust:100%;">
  <table role="presentation" width="100%" cellpadding="0" cellspacing="0" border="0" style="border-collapse:collapse;background-color:#EEF0EA;width:100%;"><tr><td align="center">
    <table role="presentation" width="100%" cellpadding="0" cellspacing="0" border="0" style="border-collapse:collapse;max-width:680px;width:100%;margin:0 auto;background-color:#F8F9F5;">
      {build_email_header(subject_date)}
      <tr><td style="padding:24px 20px 4px;">{content_block}</td></tr>
      {build_email_footer(updated_at)}
    </table>
  </td></tr></table>
</body></html>"""


def build_email_plain(subject_date: str, article: dict | None, translated_title: str | None, translated_body_html: str | None) -> str:
    updated_at = bj_now().strftime("%Y-%m-%d %H:%M")
    lines = [
        f"{DISNEWS_BRAND.upper()} / OPEN DISPATCH",
        f"EDITION / {subject_date}",
        "FREEDOM / PRIVACY / FEDERATION / DECENTRALIZATION",
        "=" * 56,
        "",
    ]
    if not article:
        lines.extend(["NO ARTICLES TODAY", "The network is quiet."])
    else:
        lines.extend([
            "01 / ENGLISH SOURCE", article["title"],
            f"PUBLISHED / {article['published_date']}",
            f"SOURCE / {article['url']}", "",
            text_from_html(article["content_html"]),
        ])
        if translated_body_html:
            lines.extend([
                "", "-" * 56, "02 / 中文翻译",
                translated_title or article["title"],
                f"发布日期 / {article['published_date']}",
                f"原文 / {article['url']}", "",
                text_from_html(translated_body_html),
            ])

    lines.extend(["", "[0] PRIVATE BY CONSTRUCTION",
                  "No remote images, web fonts, scripts or tracking pixels.",
                  "Nothing loads until you choose a link."])
    lines.extend(["", DISNEWS_NODE, f"UPDATED / {updated_at} UTC+8"])

    return "\n".join(lines).strip() + "\n"
    

def parse_recipients(mail_to: str) -> list[dict]:
    parts = [p.strip() for p in re.split(r"[,\n;]+", mail_to or "") if p.strip()]
    recipients = []

    for part in parts:
        name = ""
        addr = part

        m = re.match(r"^(.*?)\s*<([^>]+)>$", part)
        if m:
            name = m.group(1).strip().strip('"').strip("'")
            addr = m.group(2).strip()

        if "@" not in addr:
            logger.warning("Skip invalid recipient: %s", part)
            continue

        item = {"address": addr}
        if name:
            item["display_name"] = name
        recipients.append(item)

    return recipients


def send_email(subject: str, html_body: str, plain_body: str) -> None:
    maileroo_key = os.getenv("MAILEROO_API_KEY", "").strip()
    mail_from = os.getenv("MAIL_FROM", "").strip()
    mail_to = os.getenv("MAIL_TO", "").strip()

    if not maileroo_key:
        raise RuntimeError("MAILEROO_API_KEY is missing")
    if not mail_from:
        raise RuntimeError("MAIL_FROM is missing")
    if not mail_to:
        raise RuntimeError("MAIL_TO is missing")

    recipients = parse_recipients(mail_to)
    if not recipients:
        raise RuntimeError("MAIL_TO contains no valid recipients")

    payload = {
        "from": {
            "address": mail_from,
            "display_name": "Newsletter",
        },
        "to": recipients,
        "subject": subject,
        "plain": plain_body,
        "html": html_body,
    }

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {maileroo_key}",
    }

    logger.info("Sending email to %s recipient(s)", len(recipients))
    resp = requests.post(MAILEROO_API_URL, headers=headers, json=payload, timeout=60)
    if not resp.ok:
        raise RuntimeError(f"Maileroo API failed: HTTP {resp.status_code} {resp.text[:1000]}")

    logger.info("Email sent successfully")


def update_history_with_article(state: dict, article: dict) -> dict:
    records = state.get("records", [])
    if not isinstance(records, list):
        records = []

    # 避免重复记录：按 url 去重
    records = [r for r in records if r.get("url") != article["url"]]

    new_record = {
        "title": article["title"],
        "url": article["url"],
        "published_date": article["published_date"],
        "fetched_at": bj_now().strftime("%Y-%m-%d %H:%M"),
    }
    records.insert(0, new_record)
    records = records[:10]

    state["updated_at"] = bj_now().strftime("%Y-%m-%d %H:%M")
    state["records"] = records
    return state


def render_archive_page(state: dict) -> str:
    updated_at = state.get("updated_at") or bj_now().strftime("%Y-%m-%d %H:%M")
    records = state.get("records", []) or []

    rows = []
    for idx, rec in enumerate(records[:10], start=1):
        title = html_escape(rec.get("title", ""))
        url = html_escape(rec.get("url", ""))
        published = html_escape(rec.get("published_date", ""))
        rows.append(f"""
          <tr>
            <td style="padding:12px 10px;border-bottom:1px solid #E5E7EB;color:#6B7280;width:44px;text-align:center;">{idx}</td>
            <td style="padding:12px 10px;border-bottom:1px solid #E5E7EB;word-break:break-word;">
              <a href="{url}" style="color:#1D4ED8;text-decoration:none;font-weight:600;">{title}</a>
            </td>
            <td style="padding:12px 10px;border-bottom:1px solid #E5E7EB;word-break:break-word;">
              <a href="{url}" style="color:#2563EB;text-decoration:underline;">{url}</a>
            </td>
            <td style="padding:12px 10px;border-bottom:1px solid #E5E7EB;color:#374151;white-space:nowrap;">{published}</td>
          </tr>
        """)

    if not rows:
        rows_html = """
          <tr>
            <td colspan="4" style="padding:18px;color:#6B7280;text-align:center;">No records yet.</td>
          </tr>
        """
    else:
        rows_html = "\n".join(rows)

    return f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>DisNews Archive</title>
  <style>
    body {{
      margin: 0;
      background: #F3F4F6;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue",
                   Arial, "Noto Sans", "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei", sans-serif;
      color: #111827;
    }}
    .wrap {{
      max-width: 1080px;
      margin: 0 auto;
      padding: 24px 16px 40px;
    }}
    .card {{
      background: #fff;
      border: 1px solid #E5E7EB;
      border-radius: 16px;
      overflow: hidden;
      box-shadow: 0 1px 2px rgba(0,0,0,.04);
    }}
    .header {{
      background: linear-gradient(135deg, #0F172A 0%, #111827 100%);
      color: #fff;
      padding: 24px 20px;
    }}
    .header h1 {{
      margin: 0;
      font-size: 24px;
      line-height: 1.3;
    }}
    .header p {{
      margin: 8px 0 0;
      color: #E2E8F0;
      font-size: 14px;
      line-height: 1.6;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      table-layout: fixed;
    }}
    thead th {{
      background: #F9FAFB;
      text-align: left;
      padding: 12px 10px;
      border-bottom: 1px solid #E5E7EB;
      font-size: 13px;
      color: #374151;
    }}
    @media (max-width: 720px) {{
      .hide-mobile {{
        display: none;
      }}
      table {{
        table-layout: auto;
      }}
    }}
  </style>
</head>
<body>
  <div class="wrap">
    <div class="card">
      <div class="header">
        <h1>🐾 DisNews Archive</h1>
        <p>Updated at {html_escape(updated_at)} UTC+8</p>
      </div>
      <div style="padding:16px;">
        <table>
          <thead>
            <tr>
              <th style="width:44px;text-align:center;">#</th>
              <th>Title</th>
              <th>URL</th>
              <th style="width:180px;" class="hide-mobile">Published date</th>
            </tr>
          </thead>
          <tbody>
            {rows_html}
          </tbody>
        </table>
      </div>
    </div>
  </div>
</body>
</html>"""


def main() -> int:
    ensure_dirs()
    session = make_session()

    subject_date = bj_date_str()
    subject = f"🐾 DisNews - {subject_date}"
    now_bj = bj_now().strftime("%Y-%m-%d %H:%M")

    state = load_state()
    article = None
    translated_title = None
    translated_body_html = None

    try:
        latest_url = get_latest_article_url(session)
        article = fetch_article(session, latest_url)
        logger.info("Latest article: %s", article["title"])
    except Exception as exc:
        logger.exception("Failed to fetch latest article: %s", exc)
        article = None

    if article:
        try:
            # 标题翻译失败不影响正文翻译；标题失败则回退英文
            try:
                translated_title = translate_title_to_zh(article["title"])
                logger.info("Title translated successfully")
            except Exception as exc:
                logger.warning("Title translation failed, fallback to original title: %s", exc)
                translated_title = article["title"]

            translated_body_html = translate_html_to_zh(article["content_html"])
            logger.info("Article body translated successfully")
        except NonRetryableTranslationError as exc:
            logger.error("Translation stopped by non-retryable error, sending English only: %s", exc)
            translated_body_html = None
            translated_title = None
        except Exception as exc:
            logger.error("Translation failed, sending English only: %s", exc)
            translated_body_html = None
            translated_title = None

        # 更新历史记录
        state = update_history_with_article(state, article)
        save_state(state)
        write_page(render_archive_page(state))
    else:
        # 没拿到文章，也要把页面更新时间刷新
        state["updated_at"] = now_bj
        save_state(state)
        write_page(render_archive_page(state))

    html_body = build_email_html(subject_date, article, translated_title, translated_body_html)
    plain_body = build_email_plain(subject_date, article, translated_title, translated_body_html)

    try:
        send_email(subject, html_body, plain_body)
    except Exception as exc:
        logger.exception("Email sending failed: %s", exc)
        return 1

    logger.info("Done")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        logger.warning("Interrupted")
        raise SystemExit(130)

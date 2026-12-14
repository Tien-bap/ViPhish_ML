from __future__ import annotations

from collections import Counter
import ipaddress
import math
import re
import urllib.parse
from html.parser import HTMLParser

import pandas as pd
from bs4 import BeautifulSoup


FEATURE_GROUPS = {
    "URL_ONLY": ("url",),
    "HTML_ONLY": ("html",),
    "DOM_ONLY": ("dom",),
    "TEXT_ONLY": ("text",),
    "URL_HTML": ("url", "html"),
    "URL_HTML_DOM": ("url", "html", "dom"),
    "ALL_FEATURES": ("url", "html", "dom", "text"),
}

URL_TERMS = ("login", "signin", "verify", "account", "secure", "update", "password", "bank", "wallet", "dangnhap", "xacminh", "taikhoan", "matkhau", "baomat")
TEXT_TERMS = {
    "login": ("login", "log in", "sign in", "signin", "đăng nhập", "dang nhap"),
    "password": ("password", "passcode", "mật khẩu", "mat khau", "mã pin", "ma pin"),
    "verification": ("verify", "verification", "xác minh", "xac minh", "xác thực", "xac thuc", "định danh", "dinh danh"),
    "urgency": ("urgent", "immediately", "suspended", "expire", "khẩn cấp", "khan cap", "ngay lập tức", "ngay lap tuc", "hết hạn", "het han"),
    "financial": ("bank", "payment", "wallet", "credit", "ngân hàng", "ngan hang", "thanh toán", "thanh toan", "ví", "tài khoản"),
}
VI_WORDS = frozenset("của và là có bạn tài khoản ngân hàng đăng nhập mật khẩu xác minh xác thực thanh toán thông tin vui lòng nhập mã bảo mật khách hàng dịch vụ".split())
_JS_OBFUSCATION = re.compile(r"\b(?:eval\s*\(|atob\s*\(|fromCharCode\s*\(|unescape\s*\(|document\.write\s*\()", re.I)
_JS_REDIRECT = re.compile(r"(?:window\s*\.\s*location|location\s*\.\s*(?:href|assign|replace)|location\s*=)", re.I)
_VI_CHARS = re.compile(r"[ăâđêôơưĂÂĐÊÔƠƯáàảãạấầẩẫậắằẳẵặéèẻẽẹếềểễệíìỉĩịóòỏõọốồổỗộớờởỡợúùủũụứừửữựýỳỷỹỵ]", re.I)


def _entropy(value: str) -> float:
    if not value:
        return 0.0
    counts = Counter(value)
    return -sum((n / len(value)) * math.log2(n / len(value)) for n in counts.values())


def _url_features(url: str) -> dict:
    p = urllib.parse.urlsplit(url)
    host = (p.hostname or "").lower()
    try:
        ipaddress.ip_address(host)
        is_ip = 1
    except ValueError:
        is_ip = 0
    host_labels = [x for x in host.split(".") if x]
    path = urllib.parse.unquote(p.path)
    low = url.lower()
    return {
        "url_length": len(url), "url_host_length": len(host),
        "url_subdomain_count": max(0, len(host_labels) - 2),
        "url_dot_count": url.count("."), "url_hyphen_count": url.count("-"),
        "url_digit_count": sum(ch.isdigit() for ch in url),
        "url_special_count": sum(not ch.isalnum() for ch in url),
        "url_is_ip": is_ip, "url_https": int(p.scheme.lower() == "https"),
        "url_query_parameter_count": len(urllib.parse.parse_qsl(p.query, keep_blank_values=True)),
        "url_path_depth": len([x for x in path.split("/") if x]),
        "url_suspicious_keyword_count": sum(term in low for term in URL_TERMS),
        "url_punycode": int("xn--" in host), "url_entropy": _entropy(url),
        "url_has_at": int("@" in p.netloc), "url_has_port": int(p.port is not None),
        "url_fragment_length": len(p.fragment), "url_query_length": len(p.query),
    }


def _external(value: str | None, base_url: str) -> bool:
    if not value:
        return False
    resolved = urllib.parse.urlsplit(urllib.parse.urljoin(base_url, value))
    base = urllib.parse.urlsplit(base_url)
    return resolved.scheme in {"http", "https"} and (resolved.hostname or "").lower() != (base.hostname or "").lower()


class _HTMLCounter(HTMLParser):
    def __init__(self, base_url: str):
        super().__init__(convert_charrefs=True)
        self.base_url = base_url
        self.counts = Counter()
        self.in_script = False
        self.form_depth = 0

    def handle_starttag(self, tag, attrs):
        self._start(tag, attrs)

    def handle_startendtag(self, tag, attrs):
        self._start(tag, attrs)

    def handle_endtag(self, tag):
        if tag.lower() == "script":
            self.in_script = False
        if tag.lower() == "form":
            self.form_depth = max(0, self.form_depth - 1)

    def _start(self, tag, attrs):
        tag = tag.lower()
        attrs = {str(k).lower(): v for k, v in attrs}
        self.counts["tag_count"] += 1
        if tag == "script":
            self.counts["script_count"] += 1
            self.in_script = True
            if attrs.get("src") and _external(attrs.get("src"), self.base_url):
                self.counts["external_script_count"] += 1
        if tag == "form":
            self.counts["form_count"] += 1
            self.form_depth += 1
            action = attrs.get("action")
            if not action:
                self.counts["form_without_action_count"] += 1
            else:
                self.counts["form_action_count"] += 1
                self.counts["form_external_action_count"] += int(_external(action, self.base_url))
                action_url = urllib.parse.urlsplit(urllib.parse.urljoin(self.base_url, action))
                self.counts["form_https_action_count"] += int(action_url.scheme.lower() == "https")
                self.counts["form_relative_action_count"] += int(not action_url.scheme and not action.startswith("//"))
        if tag == "input":
            self.counts["input_count"] += 1
            kind = str(attrs.get("type") or "").lower()
            if kind == "password":
                self.counts["password_input_count"] += 1
                if self.form_depth:
                    self.counts["form_with_password_count"] += 1
            if kind == "hidden" or "hidden" in attrs:
                self.counts["hidden_input_count"] += 1
        if tag == "iframe":
            self.counts["iframe_count"] += 1
        if tag == "a" and attrs.get("href"):
            self.counts["link_count"] += 1
            self.counts["external_link_count"] += int(_external(attrs.get("href"), self.base_url))
        resource_attr = {"img": "src", "iframe": "src", "link": "href", "source": "src", "video": "src", "audio": "src"}.get(tag)
        if resource_attr and attrs.get(resource_attr):
            self.counts["external_resource_count"] += int(_external(attrs.get(resource_attr), self.base_url))
        if tag == "meta" and str(attrs.get("http-equiv") or "").lower() == "refresh":
            self.counts["meta_refresh_count"] += 1
        self.counts["inline_event_handler_count"] += sum(str(name).startswith("on") for name in attrs)

    def handle_data(self, data):
        if self.in_script:
            self.counts["script_text_length"] += len(data)
            self.counts["js_redirect_count"] += sum(1 for _ in _JS_REDIRECT.finditer(data))
            self.counts["obfuscation_indicator_count"] += sum(1 for _ in _JS_OBFUSCATION.finditer(data))


class _TagSignature(HTMLParser):
    def __init__(self, max_tokens: int = 30000):
        super().__init__(convert_charrefs=True)
        self.max_tokens = max_tokens
        self.tokens: list[str] = []

    def handle_starttag(self, tag, attrs):
        if len(self.tokens) < self.max_tokens:
            names = sorted(str(k).lower() for k, _ in attrs)
            self.tokens.append("<" + tag.lower() + " " + " ".join(names) + ">")

    def handle_startendtag(self, tag, attrs):
        self.handle_starttag(tag, attrs)

    def handle_endtag(self, tag):
        if len(self.tokens) < self.max_tokens:
            self.tokens.append("</" + tag.lower() + ">")


def html_structural_signature(html: str, max_tokens: int = 30000) -> str:
    """Compact tag/attribute-name sequence, excluding text and script payloads."""
    parser = _TagSignature(max_tokens=max_tokens)
    parser.feed(html)
    parser.close()
    return " ".join(parser.tokens)


def _html_features(html: str, base_url: str) -> dict:
    parser = _HTMLCounter(base_url)
    parser.feed(html)
    parser.close()
    c = parser.counts
    return {
        "html_length": len(html), "html_tag_count": c["tag_count"], "html_script_count": c["script_count"],
        "html_external_script_count": c["external_script_count"], "html_iframe_count": c["iframe_count"],
        "html_link_count": c["link_count"], "html_external_link_count": c["external_link_count"],
        "html_form_count": c["form_count"], "html_input_count": c["input_count"],
        "html_form_action_count": c["form_action_count"],
        "html_form_without_action_count": c["form_without_action_count"],
        "html_form_external_action_count": c["form_external_action_count"],
        "html_form_https_action_count": c["form_https_action_count"],
        "html_form_relative_action_count": c["form_relative_action_count"],
        "html_password_input_count": c["password_input_count"], "html_hidden_input_count": c["hidden_input_count"],
        "html_external_resource_count": c["external_resource_count"],
        "html_meta_refresh_count": c["meta_refresh_count"],
        "html_js_redirect_count": c["js_redirect_count"],
        "html_inline_event_handler_count": c["inline_event_handler_count"],
        "html_obfuscation_indicator_count": c["obfuscation_indicator_count"],
        "html_has_password_field": int(c["password_input_count"] > 0),
        "html_has_login_form": int(c["form_with_password_count"] > 0),
        "html_script_text_length": c["script_text_length"],
    }


def _preorder_depth(structure: list[dict]) -> int:
    """Compute depth from the extractor's flat preorder rows and direct-child counts."""
    stack: list[list[int]] = []  # [remaining children, depth]
    max_depth = 0
    for row in structure:
        while stack and stack[-1][0] == 0:
            stack.pop()
        depth = stack[-1][1] + 1 if stack else 1
        if stack:
            stack[-1][0] -= 1
        max_depth = max(max_depth, depth)
        stack.append([int(row.get("children", 0)), depth])
    return max_depth


def _preorder_form_password_count(structure: list[dict]) -> int:
    stack: list[list[object]] = []  # [remaining direct children, tag]
    count = 0
    for row in structure:
        while stack and stack[-1][0] == 0:
            stack.pop()
        tag = str(row.get("tag", "")).lower()
        if tag == "input" and str(row.get("attributes", {}).get("type", "")).lower() == "password":
            if any(ancestor[1] == "form" for ancestor in stack):
                count += 1
        if stack:
            stack[-1][0] -= 1
        stack.append([int(row.get("children", 0)), tag])
    return count


def _dom_features(dom: dict | str) -> dict:
    if isinstance(dom, dict):
        structure = dom.get("structure", [])
        tags = [str(row.get("tag", "")).lower() for row in structure]
        forms, inputs, links = dom.get("forms", []), dom.get("inputs", []), dom.get("links", [])
        attrs = [row.get("attributes", {}) for row in inputs]
        return {
            "dom_node_count": len(structure), "dom_max_depth": _preorder_depth(structure),
            "dom_truncated": int(bool(dom.get("truncated"))),
            "dom_form_count": len(forms), "dom_input_count": len(inputs), "dom_link_count": len(links),
            "dom_password_input_count": sum(str(a.get("type", "")).lower() == "password" for a in attrs),
            "dom_hidden_input_count": sum(str(a.get("type", "")).lower() == "hidden" for a in attrs),
            "dom_iframe_count": len(dom.get("iframes", [])),
            "dom_script_count": tags.count("script"), "dom_button_count": len(dom.get("buttons", [])),
            "dom_meta_count": len(dom.get("meta", [])),
            "dom_form_with_password_count": _preorder_form_password_count(structure),
        }
    soup = BeautifulSoup(dom, "html.parser")
    tags = soup.find_all(True)
    inputs = soup.find_all("input")
    forms = soup.find_all("form")
    return {
        "dom_node_count": len(tags), "dom_max_depth": max((len(list(x.parents)) for x in tags), default=0),
        "dom_truncated": float("nan"), "dom_form_count": len(forms), "dom_input_count": len(inputs),
        "dom_link_count": len(soup.find_all("a", href=True)),
        "dom_password_input_count": sum((n.get("type") or "").lower() == "password" for n in inputs),
        "dom_hidden_input_count": sum((n.get("type") or "").lower() == "hidden" for n in inputs),
        "dom_iframe_count": len(soup.find_all("iframe")), "dom_script_count": len(soup.find_all("script")),
        "dom_button_count": len(soup.find_all("button")), "dom_meta_count": len(soup.find_all("meta")),
        "dom_form_with_password_count": sum(bool(f.find("input", attrs={"type": re.compile("password", re.I)})) for f in forms),
    }


def _text_features(text: str) -> dict:
    low = text.lower()
    words = re.findall(r"[^\W_]+", low, flags=re.UNICODE)
    vietnamese_count = len(_VI_CHARS.findall(text))
    vi_word_count = sum(w in VI_WORDS for w in words)
    alpha_count = sum(ch.isalpha() for ch in text)
    result = {
        "text_char_count": len(text), "text_word_count": len(words),
        "text_unique_word_count": len(set(words)), "text_vietnamese_diacritic_count": vietnamese_count,
        "text_vietnamese_diacritic_ratio": vietnamese_count / max(alpha_count, 1),
        "text_vietnamese_lexicon_count": vi_word_count,
        "text_has_vietnamese_indicator": int(vietnamese_count > 0 or vi_word_count > 0),
        "text_has_latin": int(any("a" <= ch.lower() <= "z" for ch in text)),
    }
    for name, terms in TEXT_TERMS.items():
        result[f"text_{name}_keyword_count"] = sum(low.count(term) for term in terms)
    return result


def extract_features(samples: list[dict]) -> pd.DataFrame:
    """Create only content-derived scalar features; excludes all IDs and review metadata."""
    rows = []
    for sample in samples:
        row = {}
        row.update(_url_features(sample["url"]))
        row.update(_html_features(sample["html"], sample["url"]))
        row.update(_dom_features(sample["dom"]))
        row.update(_text_features(sample["visible_text"]))
        rows.append(row)
    frame = pd.DataFrame(rows).replace([float("inf"), -float("inf")], float("nan"))
    frame.index = pd.Index([s["sample_id"] for s in samples], name="sample_id")
    return frame


def raw_texts(samples: list[dict]) -> list[str]:
    return [sample["visible_text"] for sample in samples]

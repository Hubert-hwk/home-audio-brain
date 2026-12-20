"""Web 看板三语国际化（zh / en / ja）与移动端抽屉响应式契约测试."""

from __future__ import annotations

import json
import re
import threading
import urllib.request
from pathlib import Path

from core.demo import build_demo_config, seed_demo_sandbox
from core.memory import MemoryStore
from core.web_server import create_web_server

_WEB_UI_PATH = Path(__file__).resolve().parent.parent / "core" / "web_ui.html"
_I18N_BLOCK_RE = re.compile(
    r'<script\s+id="hab-i18n-data"\s+type="application/json">\s*(\{.*?\})\s*</script>',
    re.DOTALL,
)
_PLACEHOLDER_RE = re.compile(r"\{([a-zA-Z0-9_]+)\}")
_DATA_I18N_ATTR_RE = re.compile(
    r'data-i18n(?:-(?:placeholder|title|aria-label))?="([^"]+)"'
)
_JS_T_CALL_RE = re.compile(r"""\bt\(\s*['"]([a-z0-9_.]+)['"]""")


def _load_html_and_i18n() -> tuple[str, dict[str, dict[str, str]]]:
    html = _WEB_UI_PATH.read_text(encoding="utf-8")
    m = _I18N_BLOCK_RE.search(html)
    assert m is not None, "未在 web_ui.html 中找到 <script id='hab-i18n-data' type='application/json'>"
    data = json.loads(m.group(1))
    return html, data


def test_trilingual_dictionary_keys_and_placeholders_strict_parity() -> None:
    _, i18n = _load_html_and_i18n()
    assert set(i18n.keys()) == {"zh", "en", "ja"}

    zh_keys = set(i18n["zh"].keys())
    en_keys = set(i18n["en"].keys())
    ja_keys = set(i18n["ja"].keys())

    assert len(zh_keys) >= 120
    assert zh_keys == en_keys, f"zh 与 en 键不一致：diff={zh_keys ^ en_keys}"
    assert zh_keys == ja_keys, f"zh 与 ja 键不一致：diff={zh_keys ^ ja_keys}"

    for key in sorted(zh_keys):
        for lang in ("zh", "en", "ja"):
            val = i18n[lang][key]
            assert isinstance(val, str) and val.strip(), f"{lang}.{key} 不能为空"

        zh_ph = set(_PLACEHOLDER_RE.findall(i18n["zh"][key]))
        en_ph = set(_PLACEHOLDER_RE.findall(i18n["en"][key]))
        ja_ph = set(_PLACEHOLDER_RE.findall(i18n["ja"][key]))
        assert zh_ph == en_ph == ja_ph, (
            f"键 {key!r} 的插值占位符三语不一致：zh={zh_ph}, en={en_ph}, ja={ja_ph}"
        )


def test_all_dom_and_js_i18n_references_exist_in_dictionary() -> None:
    html, i18n = _load_html_and_i18n()
    known_keys = set(i18n["en"].keys())

    dom_keys = set(_DATA_I18N_ATTR_RE.findall(html))
    assert len(dom_keys) >= 20
    missing_dom = dom_keys - known_keys
    assert not missing_dom, f"HTML data-i18n* 引用了未定义的键：{missing_dom}"

    js_keys = set(_JS_T_CALL_RE.findall(html))
    assert len(js_keys) >= 70
    missing_js = js_keys - known_keys
    assert not missing_js, f"JS t(...) 调用了未定义的键：{missing_js}"


def test_mobile_drawer_a11y_hooks_and_zero_innerhtml() -> None:
    html, _ = _load_html_and_i18n()

    # 安全底线：禁止使用 innerHTML 拼接 DOM
    assert ".innerHTML" not in html

    # 移动端抽屉、安全区与无障碍关键钩子
    required_snippets = (
        "viewport-fit=cover",
        'id="mobileTopbar"',
        'id="drawerOpenBtn"',
        'id="drawerCloseBtn"',
        'id="drawerBackdrop"',
        'id="sidebarDrawer"',
        'id="langSelect"',
        'id="mobileLangSelect"',
        'aria-controls="sidebarDrawer"',
        "safe-area-inset-bottom",
        "safe-area-inset-top",
        "mainEl.inert",
        "prefers-reduced-motion: reduce",
    )
    for snippet in required_snippets:
        assert snippet in html, f"缺少响应式/无障碍关键实现：{snippet}"


def test_web_server_serves_i18n_html_cleanly(tmp_path: Path) -> None:
    sandbox = tmp_path / "ui_smoke"
    seed_demo_sandbox(sandbox)
    cfg = build_demo_config(sandbox)
    store = MemoryStore(cfg.paths.memory_db)
    server = create_web_server(store, cfg, host="127.0.0.1", port=0, demo_mode=True)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(f"http://127.0.0.1:{port}/?lang=en") as resp:
            assert resp.status == 200
            body = resp.read().decode("utf-8")
        assert 'id="hab-i18n-data"' in body
        assert "Weekly Digest" in body
        assert "週次レビュー" in body
    finally:
        server.shutdown()
        server.server_close()

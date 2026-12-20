import shutil

from app.tools import browser_automation


def test_browser_endpoint_accepts_loopback_only(monkeypatch):
    monkeypatch.setenv("VESPER_CDP_ENDPOINT", "http://localhost:9222")
    assert browser_automation._endpoint() == "http://localhost:9222"
    monkeypatch.setenv("VESPER_CDP_ENDPOINT", "http://example.com:9222")
    assert browser_automation._endpoint() == ""
    monkeypatch.setenv("VESPER_CDP_ENDPOINT", "http://user:pass@127.0.0.1:9222")
    assert browser_automation._endpoint() == ""


def test_semantic_locator_allows_supported_strategies_and_rejects_script_css():
    class Page:
        def get_by_role(self, role, name, exact):
            return ("role", role, name, exact)

        def get_by_label(self, name, exact):
            return ("label", name, exact)

        def locator(self, selector):
            return ("css", selector)

    page = Page()
    assert browser_automation._locator(page, "role", "button|Save")[0] == "role"
    assert browser_automation._locator(page, "label", "Email")[0] == "label"
    assert browser_automation._locator(page, "css", "#submit")[0] == "css"
    try:
        browser_automation._locator(page, "css", "button:has-text('x'); alert(1)")
    except ValueError:
        pass
    else:
        raise AssertionError("unsafe CSS locator was accepted")


def test_browser_interaction_requires_unique_visible_locator(monkeypatch):
    class Manager:
        stopped = False

        def stop(self):
            self.stopped = True

    class Locator:
        def count(self):
            return 2

    class Page:
        def set_default_timeout(self, _timeout):
            pass

        def get_by_label(self, *_args, **_kwargs):
            return Locator()

    manager = Manager()
    monkeypatch.setattr(browser_automation, "_session", lambda: (manager, object(), [Page()]))
    result = browser_automation.interact("click", "label", "Continue")
    assert result["ok"] is False
    assert manager.stopped is True


def test_filling_browser_field_does_not_claim_form_submission(monkeypatch):
    class Manager:
        def stop(self): pass
    class Locator:
        def count(self): return 1
        def wait_for(self, **_kwargs): pass
        def fill(self, value, **_kwargs): self.value=value
        def input_value(self, **_kwargs): return self.value
    class Page:
        def set_default_timeout(self, _timeout): pass
        def get_by_placeholder(self, *_args, **_kwargs): return locator
    locator=Locator()
    monkeypatch.setattr(browser_automation, "_session", lambda: (Manager(), object(), [Page()]))
    result=browser_automation.interact("fill", "placeholder", "Search", value="MERN stack")
    assert result["ok"] and result["performed"] and result["verified"]
    assert "submitted" not in result


def test_navigation_rejects_credentials_and_non_http_schemes(monkeypatch):
    assert browser_automation.navigate("file:///C:/secret.txt")["ok"] is False
    assert browser_automation.navigate("https://user:pass@example.test/")["ok"] is False


def test_browser_click_reports_navigation_and_verification(monkeypatch):
    class Manager:
        def stop(self): pass

    class Locator:
        def count(self): return 1
        def wait_for(self, **_kwargs): pass
        def click(self, **_kwargs): self.clicked = True

    class Page:
        def set_default_timeout(self, _timeout): pass
        def get_by_role(self, *_args, **_kwargs): return locator
        def wait_for_load_state(self, *args, **_kwargs): pass
        def title(self): return self._title
        @property
        def url(self): return self._url

    locator = Locator()
    page = Page()
    page._url = "https://www.youtube.com/"
    page._title = "YouTube"
    def session():
        return (Manager(), object(), [page])
    monkeypatch.setattr(browser_automation, "_session", session)
    result = browser_automation.interact("click", "role", "button|Search", tab_index=0)
    assert result["ok"] is True
    assert result["performed"] is True
    assert result["verified"] is True
    assert "navigated" in result
    assert result["url"].startswith("https://")


def test_browser_press_key_submits_form(monkeypatch):
    class Manager:
        def stop(self): pass

    class Locator:
        def count(self): return 1
        def wait_for(self, **_kwargs): pass

    class Page:
        def set_default_timeout(self, _timeout): pass
        def get_by_role(self, *_args, **_kwargs): return locator
        @property
        def keyboard(self): return self
        def press(self, key, *args, **_kwargs): self.last_key = key
        def wait_for_load_state(self, *args, **_kwargs): pass
        @property
        def url(self): return "https://www.youtube.com/results?search_query=MERN+stack+tutorials"
        def title(self): return "MERN stack tutorials - YouTube"

    page = Page()
    def session():
        return (Manager(), object(), [page])
    monkeypatch.setattr(browser_automation, "_session", session)
    result = browser_automation.interact("press_key", "css", "Enter", tab_index=0)
    assert result["ok"] is True
    assert result["performed"] is True
    assert result["verified"] is True
    assert result["key"] == "Enter"
    assert "youtube.com/results" in result["url"]


def test_browser_scroll_returns_observed_position_and_rejects_bad_bounds(monkeypatch):
    class Manager:
        stopped = False
        def stop(self): self.stopped = True
    class Mouse:
        def wheel(self, x, y): self.delta = (x, y)
    class Page:
        mouse = Mouse()
        def wait_for_timeout(self, _ms): pass
        def evaluate(self, _script): return {"x": 0, "y": 720}
    manager, page = Manager(), Page()
    monkeypatch.setattr(browser_automation, "_session", lambda: (manager, object(), [page]))
    result = browser_automation.scroll(direction="down", amount=720)
    assert result == {"ok": True, "scroll_x": 0, "scroll_y": 720}
    assert page.mouse.delta == (0, 720)
    assert manager.stopped is True
    assert browser_automation.scroll(direction="sideways")["ok"] is False


def test_page_text_waits_for_client_rendered_content_and_rejects_empty_success(monkeypatch):
    class Manager:
        def stop(self): self.stopped = True
    class Body:
        def evaluate(self, _script): return {"text": "hydrated page", "truncated": False}
    class Page:
        def set_default_timeout(self, _timeout): pass
        def wait_for_function(self, script, timeout):
            assert "innerText.trim()" in script and timeout == 8000
        def locator(self, _selector): return Body()
        def title(self): return "SPA"
    manager = Manager()
    monkeypatch.setattr(browser_automation, "_session", lambda: (manager, object(), [Page()]))
    result = browser_automation.read_page_text()
    assert result["ok"] is True and result["text"] == "hydrated page"
    assert manager.stopped is True

    class EmptyPage(Page):
        def wait_for_function(self, *_args, **_kwargs): raise TimeoutError()
    monkeypatch.setattr(browser_automation, "_session", lambda: (manager, object(), [EmptyPage()]))
    assert browser_automation.read_page_text()["ok"] is False


def test_interactive_inspection_returns_bounded_untrusted_locator_hints(monkeypatch):
    class Manager:
        def stop(self): pass
    class Page:
        def evaluate(self, _script, limit):
            assert limit == 2
            return [
                {"role": "combobox", "name": "Search", "locator": {
                    "strategy": "placeholder", "target": "Search"}},
                {"role": "button", "name": "Search", "locator": {
                    "strategy": "css", "target": "#search-submit"}},
                {"role": "link", "name": "More"},
            ]
    monkeypatch.setattr(browser_automation, "_session", lambda: (Manager(), object(), [Page()]))
    result = browser_automation.inspect_interactive_elements(limit=2)
    assert result["ok"] and result["untrusted_page_data"]
    assert result["truncated"] and len(result["elements"]) == 2
    assert result["elements"][0]["locator"]["strategy"] == "placeholder"


def test_unlabeled_visible_input_gets_safe_css_locator(monkeypatch):
    class Manager:
        def stop(self): pass
    class Page:
        def wait_for_function(self, *_args, **_kwargs): pass
        def evaluate(self, *_args): return [{"role": "combobox", "name": "",
            "tag": "input", "type": "text", "placeholder": "",
            "locator": {"strategy": "css", "target": 'input[type="text"]'}}]
        def locator(self, selector): return selector
    page=Page()
    monkeypatch.setattr(browser_automation, "_session", lambda: (Manager(), object(), [page]))
    result = browser_automation.inspect_interactive_elements()
    hint = result["elements"][0]["locator"]
    assert browser_automation._locator(page, hint["strategy"], hint["target"]) == hint["target"]


def test_browser_search_request_schemas_include_generic_cdp_tools(monkeypatch):
    from dataclasses import replace
    from app.tools.registry import registry
    expected = {"browser_navigate", "browser_read_page_text",
                "browser_inspect_elements", "browser_interact"}
    for name in expected:
        monkeypatch.setitem(registry._tools, name, replace(registry.get(name), available=True))
    names = {item["function"]["name"] for item in registry.schemas(
        "Open YouTube and search for a tutorial", limit=5)}
    assert expected <= names


def test_download_filename_is_sanitized_unique_and_size_bounded(tmp_path):
    source = tmp_path / "browser-temp.bin"
    source.write_bytes(b"safe")
    destination = tmp_path / "Downloads"

    class Download:
        suggested_filename = "../unsafe?.txt"
        deleted = False

        def path(self):
            return source

        def save_as(self, target):
            shutil.copyfile(source, target)

        def delete(self):
            self.deleted = True

    first = Download()
    result = browser_automation._save_download(first, destination)
    second = browser_automation._save_download(Download(), destination)
    assert result["filename"] == "unsafe_.txt"
    assert second["filename"] == "unsafe_ (1).txt"
    assert first.deleted is True
    oversized = Download()
    blocked = browser_automation._save_download(oversized, destination, max_bytes=2)
    assert blocked["ok"] is False
    assert oversized.deleted is True

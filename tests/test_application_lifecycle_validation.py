import os

from app.tools import system_tools
from app.tools.app_discovery import DiscoveredApplication


def test_open_application_returns_ambiguity_instead_of_arbitrary_launch(monkeypatch):
    class Outcome:
        status = "ambiguous"
        application = None
        reason = "multiple matches"
        matches = ()

    monkeypatch.setattr(system_tools.application_registry, "resolve",
                        lambda _name, **_kwargs: Outcome())
    result = system_tools.open_application("Editor")

    assert result["ok"] is False
    assert result["status"] == "ambiguous"
    assert "matches" in result


def test_open_application_preserves_arguments_and_reports_pid(monkeypatch, tmp_path):
    executable = tmp_path / "fixture.exe"
    executable.write_bytes(b"MZ")
    from app.tools.app_discovery import DiscoveredApplication

    application = DiscoveredApplication(
        name="Fixture",
        executable=str(executable),
        arguments="--quiet",
        working_directory=str(tmp_path),
        source="test",
    )

    class Outcome:
        status = "resolved"
        pass

    outcome = Outcome()
    outcome.application = application

    class FakeProcess:
        pid = 4321
        def poll(self):
            return None

    class RunningProcess:
        def is_running(self):
            return True
        def children(self, recursive=False):
            return []

    class FakePsutil:
        @staticmethod
        def process_iter(_fields):
            return []
        @staticmethod
        def Process(_pid):
            return RunningProcess()

    monkeypatch.setattr(system_tools.application_registry, "resolve",
                        lambda _name, **_kwargs: outcome)
    launched = {}
    def fake_popen(command, **kwargs):
        launched["command"] = command
        launched["kwargs"] = kwargs
        return FakeProcess()
    monkeypatch.setattr(system_tools.subprocess, "Popen", fake_popen)
    monkeypatch.setitem(__import__("sys").modules, "psutil", FakePsutil)

    result = system_tools.open_application("Fixture")

    assert result["ok"] is True
    assert result["status"] == "launched"
    assert result["pid"] == 4321
    assert launched["command"][1:] == ["--quiet"]
    assert launched["kwargs"]["cwd"] == str(tmp_path)


def test_packaged_window_association_requires_exact_title_and_matching_app_id(monkeypatch):
    application = DiscoveredApplication(
        name="Calculator", executable=r"C:\Windows\explorer.exe",
        arguments=r"shell:AppsFolder\Microsoft.WindowsCalculator_8wekyb3d8bbwe!App",
        source="packaged",
    )
    identities = {101: "microsoft.windowscalculator_8wekyb3d8bbwe!app",
                  202: "another.package!app"}
    monkeypatch.setattr(system_tools, "_process_application_user_model_id",
                        lambda pid: identities.get(pid, ""))

    assert system_tools._packaged_window_process_ids(
        application, "Calculator", [101, 202, 303]) == [101]
    assert system_tools._packaged_window_process_ids(
        application, "Untitled - Calculator", [101]) == [101]
    assert system_tools._packaged_window_process_ids(
        application, "Calculator - document", [101]) == []

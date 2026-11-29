import importlib
import json
from pathlib import Path
import subprocess

import pytest


def module(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    return importlib.import_module("run_power_pair")


def test_original_power_plan_is_restored_when_child_fails(tmp_path, monkeypatch):
    m = module(monkeypatch)
    original = "64a64f24-65b9-4b56-befd-5ec1eaced9b3"
    current = [original]
    changes = []
    monkeypatch.setattr(m, "active_plan", lambda: current[0])
    def change(guid):
        changes.append(guid)
        current[0] = guid
    monkeypatch.setattr(m, "set_plan", change)
    monkeypatch.setattr(m.time, "sleep", lambda _: None)
    def fail(*args, **kwargs):
        raise subprocess.CalledProcessError(1, args[0])
    monkeypatch.setattr(m.subprocess, "run", fail)
    output = tmp_path / "output"
    monkeypatch.setattr("sys.argv", ["power-test", "--parent", str(tmp_path), "--output-dir", str(output),
                                    "--repeat", "1", "--settle-seconds", "0"])
    with pytest.raises(subprocess.CalledProcessError): m.main()
    saved = json.loads((output / "settings.json").read_text())
    assert saved["status"] == "failed" and saved["restored"] is True
    assert current[0] == original and changes[-1] == original


def test_active_plan_reads_guid_without_decoding_localized_text(monkeypatch):
    m = module(monkeypatch)
    content = b"\xff\xfe GUID: 64a64f24-65b9-4b56-befd-5ec1eaced9b3 (Silent)"
    monkeypatch.setattr(m.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 0, stdout=content))
    assert m.active_plan() == "64a64f24-65b9-4b56-befd-5ec1eaced9b3"

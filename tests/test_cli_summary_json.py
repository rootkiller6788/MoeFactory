"""``summary --json`` 的载荷必须可解析，且如实标注来源。"""

from __future__ import annotations

import json
from types import SimpleNamespace

from moefactory import cli


class FakeVersion:
    version_id = "v1-test"
    digest = "abc123"
    created_at = "2026-01-01T00:00:00+00:00"
    protocol_tag = "proto"
    corpus_digest = "corpus"
    counts = {"grid": 2, "replication": 1, "observations": 3}


class FakeFinding:
    def __init__(self, supported: bool) -> None:
        self.supported = supported


class FakeResult:
    version = FakeVersion()
    corpus_meta = {
        "name": "toy",
        "n_domains": 2,
        "n_content": 4,
        "vocab_size": 6,
        "seq_len": 5,
    }
    floor = 1.25
    grid = {"n_specs": 2, "axes": ["top_k"], "groups": []}
    findings = [FakeFinding(True), FakeFinding(True), FakeFinding(False)]


def test_summary_json_is_parseable(monkeypatch, capsys) -> None:
    monkeypatch.setattr(cli, "_result", lambda args: (FakeResult(), {}, True))
    rc = cli.cmd_summary(SimpleNamespace(json=True))
    payload = json.loads(capsys.readouterr().out)
    assert rc == 0
    assert payload["version_id"] == "v1-test"
    assert payload["source"] == "products"
    assert payload["findings"] == {"total": 3, "supported": 2}


def test_summary_json_marks_memory_source(monkeypatch, capsys) -> None:
    monkeypatch.setattr(cli, "_result", lambda args: (FakeResult(), {}, False))
    rc = cli.cmd_summary(SimpleNamespace(json=True))
    payload = json.loads(capsys.readouterr().out)
    assert rc == 0
    assert payload["source"] == "memory"

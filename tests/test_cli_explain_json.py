"""``explain --json`` 不需要任何产物，展开结果必须可被脚本消费。"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from moefactory import cli

ROOT = Path(__file__).resolve().parents[1]
SPEC_ID = "e4-k2-d12-f16-learned-aux0.1-cap2"


def test_explain_json_is_parseable(capsys) -> None:
    rc = cli.cmd_explain(
        SimpleNamespace(
            spec_id=SPEC_ID,
            config=str(ROOT / "configs" / "default.json"),
            json=True,
        )
    )
    payload = json.loads(capsys.readouterr().out)
    assert rc == 0
    assert payload["spec_id"] == SPEC_ID
    assert payload["spec"]["top_k"] == 2
    assert payload["vocab_size"] == 16
    assert payload["capacity_per_expert"] == 160.0
    assert payload["param_count"] > 0

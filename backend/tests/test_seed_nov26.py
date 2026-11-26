"""Deploy seed (gmr_agents/ops/seed.py): copied into place only when missing; shipped seed
carries no personal data."""

import json
import os
import re

from gmr_agents.ops import seed


def test_install_copies_missing_and_keeps_existing(tmp_path, monkeypatch):
    src_a, src_b = tmp_path / "a.json", tmp_path / "b.json"
    src_a.write_text('{"seed": 1}', encoding="utf-8")
    src_b.write_text('{"seed": 2}', encoding="utf-8")
    dst_a, dst_b = tmp_path / "out" / "a.json", tmp_path / "out" / "b.json"
    dst_b.parent.mkdir()
    dst_b.write_text('{"own": true}', encoding="utf-8")
    monkeypatch.setattr(seed, "targets", lambda: [(str(src_a), str(dst_a)), (str(src_b), str(dst_b))])
    assert seed.install() == [str(dst_a)]
    assert json.loads(dst_a.read_text(encoding="utf-8")) == {"seed": 1}
    assert json.loads(dst_b.read_text(encoding="utf-8")) == {"own": True}   # never overwritten
    assert seed.install() == []


def test_shipped_seed_has_no_sample_rows():
    path = os.path.join(seed.SEED_DIR, "knowledge.json")
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as fh:
        k = json.load(fh)
    arts = k.get("artifacts") or {}
    assert all("sample" not in t for t in (arts.get("data_skeleton") or {}).get("body", {}).get("tables") or [])
    assert all("sample_rows" not in t for t in ((arts.get("schema_dictionary") or {}).get("body", {}).get("tables") or {}).values())
    # Column NAMES like consumer_name are fine; real values (mobile numbers) are not.
    assert not re.findall(r"(?<![\d.])[6-9]\d{9}(?![\d.])", json.dumps(arts))

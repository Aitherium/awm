"""Scope-boundary security hardening, reserved-prefix idempotency, backup safety,
wake timeouts, and live cross-brick awgraph/awbrain integration tests."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from awm import (
    Scope,
    ScopeError,
    agent_user,
    reserved_subject,
    workspace_user,
)
from awm.integrations import backup_db, brain_evidence_lookup
from awm.wake import _call as wake_call


class TestScopeBoundaryHardening:
    @pytest.mark.parametrize("bad", ["*:*:*", "*:alice:*", "*:alice:proj"])
    def test_wildcard_tenant_is_refused(self, bad: str) -> None:
        with pytest.raises(ScopeError, match="wildcard tenant"):
            Scope.parse(bad)

    @pytest.mark.parametrize("bad", ["platform:alice:*", "platform:alice:proj"])
    def test_narrowed_platform_sentinel_is_refused(self, bad: str) -> None:
        """Regression: `platform:alice:proj` had is_platform=True and covered every tenant."""
        with pytest.raises(ScopeError, match="reserved everyone sentinel"):
            Scope.parse(bad)

    @pytest.mark.parametrize("bad", ["acme:ws-:*", "acme:ws-:proj", "acme:agent-:*"])
    def test_bare_reserved_user_prefix_without_id_is_refused(self, bad: str) -> None:
        with pytest.raises(ScopeError, match="reserved prefix with no id"):
            Scope.parse(bad)

    def test_workspace_user_is_idempotent_across_all_spellings(self) -> None:
        assert workspace_user("acme") == "ws-acme"
        assert workspace_user("ws_acme") == "ws-acme"
        assert workspace_user("ws-acme") == "ws-acme"
        assert workspace_user(workspace_user("WS_Acme")) == "ws-acme"
        assert workspace_user("") == "ws-"
        with pytest.raises(ScopeError):
            Scope("acme", workspace_user(""), "*")

    def test_agent_user_and_reserved_subject(self) -> None:
        assert agent_user("ops") == "agent-ops"
        assert agent_user("agent-ops") == "agent-ops"
        assert reserved_subject("ws-acme") == ("workspace", "acme")
        assert reserved_subject("agent-ops") == ("agent", "ops")
        assert reserved_subject("alice") == ("user", "alice")
        assert reserved_subject("*") == ("", "")


def test_backup_db_refuses_missing_file_without_creating_it(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.db"
    store = tmp_path / "backups"
    with pytest.raises(FileNotFoundError):
        backup_db(missing, store, "snap-1")
    assert not missing.exists(), "backup_db must never create an empty db on miss"


def test_wake_call_returns_124_on_timeout(monkeypatch) -> None:
    def _boom(*args, **kwargs):
        raise subprocess.TimeoutExpired(cmd=args[0], timeout=kwargs.get("timeout", 1))

    monkeypatch.setattr(subprocess, "run", _boom)
    cp = wake_call("awrise", ["list", "--json"], timeout=0.5)
    assert cp.returncode == 124
    assert "timed out" in cp.stderr


def test_brain_evidence_lookup_live_and_absent(tmp_path: Path) -> None:
    awbrain = pytest.importorskip("awbrain")
    empty = tmp_path / "no_brain"
    empty.mkdir()
    assert brain_evidence_lookup("anything", empty) is None

    src = tmp_path / "notes"
    src.mkdir()
    (src / "ops.md").write_text(
        "## Invariant\n\n"
        "- Scoped memories never cross sibling tenant boundaries under any query.\n",
        encoding="utf-8",
    )
    brain = tmp_path / "brain"
    awbrain.harvest(src, brain)
    hit = brain_evidence_lookup("sibling tenant boundaries", brain)
    assert hit is not None and hit["found"] is True
    assert hit["evidence"]["file"] == "ops.md"
    miss = brain_evidence_lookup("completely unrelated unicorn", brain)
    assert miss is not None and miss["found"] is False

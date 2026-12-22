"""Unit tests for app.repository_manager RepositoryManager, proxy detection, and job lifecycle."""
from __future__ import annotations

import builtins
import json
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.config import Settings
from app.repository_manager import (
    RepositoryManager,
    _detect_windows_os_proxy,
    _handle_remove_readonly,
    _infer_priority_paths,
    _run_git_clone,
    normalize_git_url,
)
from app.vector_store import QdrantVectorStore
from tests.test_ast_and_hybrid_rag import _make_sample_langgraph_like_repo


def test_handleRemoveReadonly_chmodOrUnlinkFails_swallowsException(tmp_path: Path):
    def failing_func(p):
        raise PermissionError("locked")

    # Should not raise
    _handle_remove_readonly(failing_func, str(tmp_path / "does-not-exist"), None)


def test_normalizeGitUrl_sshAndGenericUrls_returnsExpectedSlug():
    # Given / When
    actual_ssh_url, actual_ssh_slug = normalize_git_url("git@github.com:org/My_Repo.git")
    actual_gen_url, actual_gen_slug = normalize_git_url("https://git.internal.local/team/service-api.git")

    # Then
    assert actual_ssh_url == "git@github.com:org/My_Repo.git"
    assert actual_ssh_slug == "my_repo"
    assert actual_gen_url == "https://git.internal.local/team/service-api.git"
    assert actual_gen_slug == "service-api"


def test_detectWindowsOsProxy_allRegistryStatesAndNonWindows_parsesCleanly(monkeypatch):
    # 1. Non-Windows OS
    monkeypatch.setattr("app.repository_manager.os.name", "posix")
    assert _detect_windows_os_proxy() == (None, False)
    monkeypatch.setattr("app.repository_manager.os.name", "nt")

    def _install_fake_winreg(values: dict[str, object], open_raises: bool = False):
        class FakeKey:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        def open_key(root, sub):
            if open_raises:
                raise RuntimeError("registry unavailable")
            return FakeKey()

        def query_value(key, name):
            if name not in values:
                raise OSError("missing value")
            return values[name], 1

        fake_mod = SimpleNamespace(
            HKEY_CURRENT_USER=1,
            OpenKey=open_key,
            QueryValueEx=query_value,
        )
        monkeypatch.setitem(sys.modules, "winreg", fake_mod)

    # 2. Empty ProxyServer -> None
    _install_fake_winreg({"ProxyServer": ""})
    assert _detect_windows_os_proxy() == (None, False)

    # 3. Per-scheme mapping without scheme prefix + PAC AutoConfigURL -> prepends http:// & prefer_first=True
    _install_fake_winreg({
        "ProxyServer": "http=proxy.local:8080;https=secproxy.local:3131",
        "ProxyEnable": 0,
        "AutoConfigURL": "http://pac.local/",
    })
    assert _detect_windows_os_proxy() == ("http://secproxy.local:3131", True)

    # 4. Missing optional values (triggers OSError inside _read) -> prefer_first=False
    _install_fake_winreg({"ProxyServer": "http://directproxy:3128"})
    assert _detect_windows_os_proxy() == ("http://directproxy:3128", False)

    # 5. OpenKey raises -> returns (None, False)
    _install_fake_winreg({}, open_raises=True)
    assert _detect_windows_os_proxy() == (None, False)


def test_runGitClone_proxyStrategiesRetriesAndErrors_coversAllBranches(tmp_path: Path, monkeypatch):
    # Clear proxy env vars first
    for k in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy"):
        monkeypatch.delenv(k, raising=False)

    # 1. prefer_proxy=True -> proxy fails with connection error -> retries direct and succeeds
    monkeypatch.setattr("app.repository_manager._detect_windows_os_proxy", lambda: ("http://proxy:3131", True))
    calls: list[list[str]] = []

    def fake_run_retry(cmd, **kwargs):
        calls.append(cmd)
        if len(calls) == 1:
            return SimpleNamespace(returncode=128, stdout="", stderr="Failed to connect to proxy")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr("app.repository_manager.subprocess.run", fake_run_retry)
    stages: list[str] = []
    target = tmp_path / "clone1"
    target.mkdir()
    actual_proc = _run_git_clone("https://github.com/org/repo", target, progress_cb=stages.append)
    assert actual_proc.returncode == 0
    assert len(calls) == 2
    assert any("via system proxy" in s for s in stages)
    assert any("Retrying clone" in s for s in stages)

    # 2. prefer_proxy=False with os_proxy -> non-network 404 returns immediately without retry
    monkeypatch.setattr("app.repository_manager._detect_windows_os_proxy", lambda: ("http://proxy:3131", False))
    calls.clear()

    def fake_run_404(cmd, **kwargs):
        calls.append(cmd)
        return SimpleNamespace(returncode=128, stdout="", stderr="Repository not found")

    monkeypatch.setattr("app.repository_manager.subprocess.run", fake_run_404)
    actual_404 = _run_git_clone("https://github.com/org/missing", tmp_path / "clone2")
    assert actual_404.returncode == 128
    assert len(calls) == 1

    # 3. No OS proxy and network failure -> exhausts attempts and returns last_proc
    monkeypatch.setattr("app.repository_manager._detect_windows_os_proxy", lambda: (None, False))
    monkeypatch.setattr(
        "app.repository_manager.subprocess.run",
        lambda cmd, **kwargs: SimpleNamespace(returncode=128, stdout="", stderr="Failed to connect"),
    )
    actual_fail = _run_git_clone("https://github.com/org/fail", tmp_path / "clone3")
    assert actual_fail.returncode == 128


def test_inferPriorityPaths_explicitPaths_returnsExplicit(tmp_path: Path):
    assert _infer_priority_paths(tmp_path, ["custom/pkg"]) == ["custom/pkg"]


def test_repositoryManager_crudErrorsIncrementalManifestAndJobs_coversAllPaths(tmp_path: Path, monkeypatch):
    # Given
    sample_repo = _make_sample_langgraph_like_repo(tmp_path / "sample")
    settings = Settings(data_dir=tmp_path / "data", embedding_dim=64)
    vstore = QdrantVectorStore(local_path=settings.qdrant_local_path)
    try:
        mgr = RepositoryManager(settings, vstore)

        # list_repos when indexes_dir doesn't exist yet
        assert mgr.list_repos() == []
        settings.ensure_dirs()
        assert mgr.get_repo_summary("nonexistent") is None

        # Missing local path raises FileNotFoundError
        with pytest.raises(FileNotFoundError):
            mgr.index_repository(str(tmp_path / "does_not_exist"))

        # Empty directory with zero code files raises RuntimeError
        empty_dir = tmp_path / "empty_repo"
        empty_dir.mkdir()
        (empty_dir / "README.md").write_text("# empty", encoding="utf-8")
        with pytest.raises(RuntimeError, match="No supported source code files"):
            mgr.index_repository(str(empty_dir), repo_name="empty")

        # Index valid repo with progress_cb, then re-index with corrupt manifest AND valid manifest
        stages: list[str] = []
        s1 = mgr.index_repository(str(sample_repo), repo_name="my-repo", progress_cb=stages.append)
        assert s1.name == "my-repo"
        assert stages and "AST RAG index ready." in stages

        # find_by_url slug match when stored repo_url is a local path
        assert mgr.find_by_url("https://github.com/someone/my-repo") is not None

        # Corrupt manifest recovery
        manifest = mgr.repo_index_dir("my-repo") / "file_manifest.json"
        manifest.write_text("{corrupt json", encoding="utf-8")
        mgr.index_repository(str(sample_repo), repo_name="my-repo", incremental=True)

        # Valid incremental manifest + git rev-parse throwing exception
        real_run = subprocess.run

        def rev_parse_raises(cmd, *args, **kwargs):
            if "rev-parse" in cmd:
                raise OSError("git rev-parse unavailable")
            return real_run(cmd, *args, **kwargs)

        monkeypatch.setattr("app.repository_manager.subprocess.run", rev_parse_raises)
        mgr.index_repository(str(sample_repo), repo_name="my-repo", incremental=True)
        monkeypatch.setattr("app.repository_manager.subprocess.run", real_run)

        # Remote clone failure includes proxy tip when connection fails
        monkeypatch.setattr(
            "app.repository_manager._run_git_clone",
            lambda url, td, progress_cb=None: SimpleNamespace(returncode=128, stdout="", stderr="Failed to connect to github.com:443"),
        )
        with pytest.raises(RuntimeError, match="HTTPS_PROXY"):
            mgr.index_repository("https://github.com/org/blocked")

        # delete_repo removes both files and vector store & notifies listeners
        deleted_events: list[str] = []
        mgr.add_index_listener(deleted_events.append)
        assert mgr.delete_repo("my-repo") is True
        assert "my-repo" in deleted_events
        assert mgr.delete_repo("my-repo") is False

        # Background indexing job: success path
        job_ok = mgr.start_background_index(str(sample_repo), repo_name="bg-ok")
        for _ in range(100):
            cur = mgr.get_job(job_ok.job_id)
            if cur and cur.status in ("completed", "failed"):
                break
            time.sleep(0.05)
        final_ok = mgr.get_job(job_ok.job_id)
        assert final_ok is not None and final_ok.status == "completed" and final_ok.summary is not None

        # Background indexing job: failure path
        job_fail = mgr.start_background_index(str(tmp_path / "missing_bg"), repo_name="bg-fail")
        for _ in range(100):
            cur = mgr.get_job(job_fail.job_id)
            if cur and cur.status in ("completed", "failed"):
                break
            time.sleep(0.05)
        final_fail = mgr.get_job(job_fail.job_id)
        assert final_fail is not None and final_fail.status == "failed" and final_fail.error
    finally:
        vstore.close()

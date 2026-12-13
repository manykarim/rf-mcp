"""Unit tests for inline workspace file synchronization and path-traversal guards."""

from __future__ import annotations

from pathlib import Path

import pytest

from robotmcp.runner.workspace_sync import sync_inline_files


def test_sync_inline_files_writes_nested_files(tmp_path: Path) -> None:
    written = sync_inline_files(
        tmp_path,
        {
            "robot.toml": 'paths = ["tests"]\n',
            "tests/login.robot": "*** Test Cases ***\nDemo\n    Log    Hi\n",
        },
    )
    assert written == ["robot.toml", "tests/login.robot"]
    assert (tmp_path / "robot.toml").is_file()
    assert (tmp_path / "tests" / "login.robot").is_file()


def test_sync_inline_files_rejects_path_traversal_and_absolute_paths(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="Path traversal"):
        sync_inline_files(tmp_path, {"../escape.robot": "bad"})

    with pytest.raises(ValueError, match="Absolute paths"):
        sync_inline_files(tmp_path, {str(tmp_path / "abs.robot"): "bad"})


# --- secure-remote-http: sync limits and bounded reads ---


def test_sync_rejects_more_than_200_files(tmp_path: Path) -> None:
    files = {f"t{i}.robot": "x" for i in range(201)}
    with pytest.raises(ValueError, match="at most 200 files"):
        sync_inline_files(tmp_path, files)
    assert list(tmp_path.iterdir()) == []


def test_sync_rejects_more_than_5_mb(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="at most 5 MB"):
        sync_inline_files(tmp_path, {"big.robot": "x" * 6_000_000})
    assert list(tmp_path.iterdir()) == []


def test_sync_mixed_batch_writes_nothing(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="traversal"):
        sync_inline_files(tmp_path, {"ok.robot": "a", "../escape.robot": "b"})
    assert not (tmp_path / "ok.robot").exists()


def test_read_of_huge_file_is_bounded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from robotmcp.runner.workspace_sync import read_project_files

    big = tmp_path / "huge.log"
    big.write_bytes(b"y" * 50_000_000)
    read_sizes: list[int] = []
    real_open = Path.open

    def tracking_open(self, *args, **kwargs):
        fh = real_open(self, *args, **kwargs)
        real_read = fh.read

        def read(n=-1):
            data = real_read(n)
            read_sizes.append(len(data))
            return data

        fh.read = read
        return fh

    monkeypatch.setattr(Path, "open", tracking_open)
    res = read_project_files(tmp_path, ["huge.log", "small.txt"], 1000)
    assert res["files"]["huge.log"] == "y" * 1000
    assert res["truncated"] == ["huge.log"]
    assert max(read_sizes) <= 4096

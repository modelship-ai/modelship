"""The head's secrets file (`modelship/deploy/secrets.py`): read when it appears and when it changes, its last good
contents kept over a malformed edit, and no value ever in a log line."""

import logging
import os

import pytest

from modelship.deploy.secrets import SecretsFile, secrets_path


def _write(path, text: str) -> None:
    path.write_text(text)
    # a second write within the clock's resolution keeps the mtime; the size or inode then tells it apart
    stat = path.stat()
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000))


class TestSecretsPath:
    def test_defaults_to_the_modelship_home(self, monkeypatch, tmp_path):
        monkeypatch.delenv("MSHIP_SECRETS_FILE", raising=False)
        monkeypatch.setenv("MSHIP_HOME", str(tmp_path))
        assert secrets_path() == str(tmp_path / "secrets.yaml")

    def test_the_env_var_wins(self, monkeypatch, tmp_path):
        monkeypatch.setenv("MSHIP_HOME", str(tmp_path))
        monkeypatch.setenv("MSHIP_SECRETS_FILE", str(tmp_path / "elsewhere.yaml"))
        assert secrets_path() == str(tmp_path / "elsewhere.yaml")


class TestSecretsFile:
    def test_a_missing_file_holds_no_secrets(self, tmp_path):
        secrets = SecretsFile(str(tmp_path / "secrets.yaml"))
        assert secrets.names() == set()
        assert secrets.value("token") is None
        assert secrets.location() == f"{tmp_path / 'secrets.yaml'}, not found"
        assert not (tmp_path / "secrets.yaml").exists()

    def test_a_file_that_appears_later_is_read(self, tmp_path):
        path = tmp_path / "secrets.yaml"
        secrets = SecretsFile(str(path))
        assert secrets.names() == set()
        _write(path, "token: abc\n")
        assert secrets.value("token") == "abc"
        assert secrets.location() == str(path)

    def test_a_changed_file_is_read_again(self, tmp_path):
        path = tmp_path / "secrets.yaml"
        _write(path, "token: abc\n")
        secrets = SecretsFile(str(path))
        assert secrets.value("token") == "abc"
        _write(path, "token: rotated\nother: x\n")
        assert secrets.value("token") == "rotated"
        assert secrets.names() == {"token", "other"}

    def test_a_deleted_file_holds_no_secrets(self, tmp_path):
        path = tmp_path / "secrets.yaml"
        _write(path, "token: abc\n")
        secrets = SecretsFile(str(path))
        assert secrets.names() == {"token"}
        path.unlink()
        assert secrets.names() == set()

    def test_an_empty_file_holds_no_secrets(self, tmp_path):
        path = tmp_path / "secrets.yaml"
        _write(path, "")
        assert SecretsFile(str(path)).names() == set()

    @pytest.mark.parametrize(
        "text",
        ["token: [unclosed\n", "- a\n- b\n", "token: 12345\n", "token:\n  nested: value\n"],
        ids=["invalid-yaml", "a-list", "a-number", "a-mapping"],
    )
    def test_a_malformed_edit_keeps_the_last_good_contents_and_logs_no_value(self, tmp_path, caplog, text):
        path = tmp_path / "secrets.yaml"
        _write(path, "token: s3cr3t-value\n")
        secrets = SecretsFile(str(path))
        assert secrets.value("token") == "s3cr3t-value"
        _write(path, text.replace("value", "leaked-value").replace("unclosed", "leaked-value"))
        with caplog.at_level(logging.DEBUG, logger="modelship"):
            assert secrets.value("token") == "s3cr3t-value"
        assert "keeping its last contents" in caplog.text
        assert "s3cr3t" not in caplog.text
        assert "leaked" not in caplog.text
        assert "12345" not in caplog.text

    def test_a_malformed_file_at_start_holds_no_secrets(self, tmp_path):
        path = tmp_path / "secrets.yaml"
        _write(path, "token: [unclosed\n")
        secrets = SecretsFile(str(path))
        assert secrets.names() == set()
        assert secrets.location() == str(path)

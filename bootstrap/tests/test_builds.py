import os

from mship_bootstrap import builds


def _release(parent, name: str) -> str:
    path = os.path.join(parent, name)
    os.makedirs(os.path.join(path, "extracted"))
    return path


def test_earlier_releases_are_removed(tmp_path):
    current = _release(tmp_path, "llamacpp-b2")
    _release(tmp_path, "llamacpp-b1")
    _release(tmp_path, "llamacpp-b1-r2")
    builds.remove_other_releases(current)
    assert os.listdir(tmp_path) == ["llamacpp-b2"]


def test_the_current_release_alone_writes_nothing(tmp_path, monkeypatch, capsys):
    current = _release(tmp_path, "llamacpp-b2")

    def refuse(*_args, **_kwargs):
        raise AssertionError("nothing to remove")

    monkeypatch.setattr(builds.shutil, "rmtree", refuse)
    builds.remove_other_releases(current)
    assert capsys.readouterr().out == ""


def test_files_and_links_beside_it_are_left_alone(tmp_path):
    parent = tmp_path / "llama.cpp"
    current = _release(parent, "llamacpp-b2")
    other = _release(tmp_path, "elsewhere")
    os.symlink(other, os.path.join(parent, "link"))
    open(os.path.join(parent, "notes.txt"), "w").close()
    builds.remove_other_releases(current)
    assert sorted(os.listdir(parent)) == ["link", "llamacpp-b2", "notes.txt"]
    assert os.path.isdir(other)


def test_a_release_that_cant_be_removed_is_a_warning(tmp_path, monkeypatch, capsys):
    current = _release(tmp_path, "llamacpp-b2")
    _release(tmp_path, "llamacpp-b1")

    def refuse(path, *_args, **_kwargs):
        raise PermissionError(f"not the owner of {path}")

    monkeypatch.setattr(builds.shutil, "rmtree", refuse)
    builds.remove_other_releases(current)
    assert "warning: couldn't remove" in capsys.readouterr().err


def test_a_missing_parent_is_nothing_to_do(tmp_path):
    builds.remove_other_releases(os.path.join(tmp_path, "absent", "llamacpp-b2"))

"""ensure_image pulls exactly when the image is missing (no Docker needed)."""

import pytest

from parity.serving import container

MISSING = "[]\n"  # what `docker image inspect` prints (exit 1) for an image that isn't local
PRESENT = '[{"Id": "sha256:0123"}]\n'


def _fake_docker(monkeypatch: pytest.MonkeyPatch, inspect_output: str) -> list[tuple[str, ...]]:
    calls: list[tuple[str, ...]] = []

    def docker(*args: str, timeout: float = 600, check: bool = True) -> str:
        calls.append(args)
        return inspect_output if args[:2] == ("image", "inspect") else ""

    monkeypatch.setattr(container, "docker", docker)
    return calls


def test_a_missing_image_is_pulled(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _fake_docker(monkeypatch, MISSING)
    container.ensure_image("example/server:1", pull=True)
    assert ("pull", "--quiet", "example/server:1") in calls


def test_a_present_image_is_not_pulled(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _fake_docker(monkeypatch, PRESENT)
    container.ensure_image("example/server:1", pull=True)
    assert all(c[0] != "pull" for c in calls)


@pytest.mark.parametrize("output", [MISSING, ""])
def test_a_missing_image_without_pull_is_an_error(
    monkeypatch: pytest.MonkeyPatch, output: str
) -> None:
    _fake_docker(monkeypatch, output)
    with pytest.raises(container.DockerError, match="not present locally"):
        container.ensure_image("example/server:1", pull=False)

"""Static checks of the Compose storage-isolation contract (no Docker daemon needed).

The base file pins Cloudflare to its own volume; the OpenAI override pins OpenAI to the
ORIGINAL volume, declared external so Compose can never create or delete it.
"""

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
ORIGINAL_VOLUME = "documind-ai_documind-data"


class _ComposeLoader(yaml.SafeLoader):
    pass


# Compose merge tags (e.g. `!override`) are not standard YAML.
_ComposeLoader.add_constructor("!override", lambda loader, node: loader.construct_sequence(node))
_ComposeLoader.add_constructor("!reset", lambda loader, node: None)


def load(name: str) -> dict:
    return yaml.load((ROOT / name).read_text(), Loader=_ComposeLoader)  # noqa: S506


def test_base_pins_cloudflare_to_its_own_volume() -> None:
    base = load("docker-compose.yml")
    backend = base["services"]["backend"]
    assert backend["environment"]["EMBEDDING_PROVIDER"] == "cloudflare"
    assert backend["environment"]["DATA_DIR"] == "/app/data-cloudflare"
    assert backend["volumes"] == ["documind-data-cloudflare:/app/data-cloudflare"]
    assert set(base["volumes"]) == {"documind-data-cloudflare"}
    # The original volume is not declared, so `down -v` on this file cannot remove it.
    assert "documind-data" not in base["volumes"]
    assert ORIGINAL_VOLUME not in (ROOT / "docker-compose.yml").read_text().split("#")[0]


def test_openai_override_uses_original_volume_as_external() -> None:
    override = load("docker-compose.openai.yml")
    backend = override["services"]["backend"]
    assert backend["environment"]["EMBEDDING_PROVIDER"] == "openai"
    assert backend["environment"]["DATA_DIR"] == "/app/data"
    assert backend["volumes"] == ["documind-data-openai:/app/data"]
    vol = override["volumes"]["documind-data-openai"]
    assert vol == {"external": True, "name": ORIGINAL_VOLUME}
    assert "!override" in (ROOT / "docker-compose.openai.yml").read_text()  # replace, not merge


def test_backend_image_prepares_both_data_directories() -> None:
    dockerfile = (ROOT / "backend" / "Dockerfile").read_text()
    assert "/app/data /app/data-cloudflare" in dockerfile
    assert "DATA_DIR=/app/data-cloudflare" in dockerfile


def test_backend_port_bound_to_loopback_only() -> None:
    backend = load("docker-compose.yml")["services"]["backend"]
    assert backend["ports"] == ["127.0.0.1:${BACKEND_PORT:-8000}:8000"]

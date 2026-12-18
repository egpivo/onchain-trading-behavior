"""The vendored engine must stay byte-identical to the frozen V1 engine."""
import hashlib
from pathlib import Path

FROZEN_SHA256 = "446dfe975008711fc87517ecc6f39a6d1b2745e6bffeced2dcd27100efd5279c"


def test_engine_body_matches_frozen_file():
    text = (Path(__file__).parents[1] / "src/latent_response_logit/engine.py").read_bytes()
    body = text.split(b"# --- BEGIN FROZEN ---\n", 1)[1]
    assert hashlib.sha256(body).hexdigest() == FROZEN_SHA256

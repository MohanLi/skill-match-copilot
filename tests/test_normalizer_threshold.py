from pathlib import Path

import pytest

from src.p2_normalize.normalizer import Normalizer


@pytest.mark.parametrize(("encoder", "expected"), [
    ("ConTeXT-Skill-Extraction-base", 0.64),
    ("p2_biencoder", 0.70),
    ("unknown-encoder", 0.50),
])
def test_threshold_uses_the_current_encoders_sweep(encoder, expected, capsys):
    normalizer = Normalizer.__new__(Normalizer)
    normalizer.encoder_path = str(Path("models") / encoder)

    assert normalizer._tuned_threshold() == expected
    output = capsys.readouterr().out
    if encoder == "unknown-encoder":
        assert "WARNING" in output and encoder in output and "0.5" in output
    else:
        assert "WARNING" not in output

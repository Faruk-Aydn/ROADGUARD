"""Guards for the candidate checkpoint comparison CLI."""

from pathlib import Path

import pytest

from scripts.model_evaluation import run_val_compare as rvc


def test_internal_test_requires_explicit_final_flag() -> None:
    assert rvc.resolve_split("val", final=False) == "val"
    assert rvc.resolve_split("validation", final=False) == "val"
    with pytest.raises(ValueError, match="reserved"):
        rvc.resolve_split("internal_test", final=False)
    assert rvc.resolve_split("internal_test", final=True) == "test"
    with pytest.raises(ValueError):
        rvc.resolve_split("train", final=True)


def test_cli_rejects_missing_weights_and_guarded_split(tmp_path: Path) -> None:
    out = tmp_path / "out.json"
    assert (
        rvc.main(
            [
                "--weights",
                str(tmp_path / "nope.pt"),
                "--label",
                "x",
                "--output",
                str(out),
            ]
        )
        == 1
    )
    assert (
        rvc.main(
            [
                "--weights",
                str(tmp_path / "nope.pt"),
                "--label",
                "x",
                "--output",
                str(out),
                "--split",
                "internal_test",
            ]
        )
        == 1
    )
    assert not out.exists()

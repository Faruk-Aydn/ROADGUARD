"""GPU-free unit tests for RoadGuard training configuration and safety guards."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from scripts.training import build_e2_manifest as e2m
from scripts.training import train_rdd2022 as tr


def _fake_gpu_info(device: str = "0") -> dict[str, Any]:
    return {
        "device": device,
        "device_index": 0,
        "cuda_available": True,
        "torch_version": "2.6.0+cu124",
        "cuda_version": "12.4",
        "gpu_name": "Mock RTX 3050",
        "compute_capability": "8.6",
        "total_vram_mb": 4095.6,
        "free_vram_mb": 3290.2,
        "used_vram_mb": 805.4,
    }


def _create_fixture_workspace(tmp_path: Path) -> dict[str, Any]:
    weights_dir = tmp_path / "weights"
    weights_dir.mkdir()
    weights_path = weights_dir / "rdd2022-yolov8s.pt"
    weights_path.write_bytes(b"mock-baseline-checkpoint-bytes")
    sha = tr.compute_file_sha256(weights_path)

    ds_dir = tmp_path / "dataset"
    (ds_dir / "images" / "train").mkdir(parents=True)
    (ds_dir / "images" / "val").mkdir(parents=True)
    (ds_dir / "images" / "internal_test").mkdir(parents=True)
    (ds_dir / "images" / "train" / "sample_train.jpg").write_bytes(b"fake-jpg")
    (ds_dir / "images" / "val" / "sample_val.jpg").write_bytes(b"fake-jpg")
    (ds_dir / "images" / "internal_test" / "sample_test.jpg").write_bytes(b"fake-jpg")
    (ds_dir / "labels" / "train").mkdir(parents=True)
    (ds_dir / "labels" / "val").mkdir(parents=True)
    (ds_dir / "labels" / "train" / "sample_train.txt").write_text(
        "0 0.5 0.5 0.2 0.2\n", encoding="utf-8"
    )
    (ds_dir / "labels" / "val" / "sample_val.txt").write_text(
        "3 0.5 0.5 0.2 0.2\n", encoding="utf-8"
    )
    ds_yaml = ds_dir / "data.yaml"
    ds_yaml.write_text(
        yaml.safe_dump(
            {
                "path": ".",
                "train": "images/train",
                "val": "images/val",
                "test": "images/internal_test",
                "names": {
                    0: "longitudinal_crack",
                    1: "transverse_crack",
                    2: "alligator_crack",
                    3: "pothole",
                },
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    project_dir = tmp_path / "runs" / "finetune"
    cfg_data = {
        "model_checkpoint": str(weights_path),
        "expected_checkpoint_sha256": sha,
        "dataset_yaml": str(ds_yaml),
        "train_split": "train",
        "val_split": "val",
        "imgsz": 512,
        "batch": 2,
        "workers": 2,
        "cache": False,
        "device": "0",
        "amp": True,
        "optimizer": "AdamW",
        "lr0": 0.0005,
        "lrf": 0.05,
        "cos_lr": True,
        "weight_decay": 0.0005,
        "warmup_epochs": 3.0,
        "epochs": 15,
        "patience": 5,
        "mosaic": 0.5,
        "mixup": 0.0,
        "close_mosaic": 5,
        "freeze": 0,
        "seed": 42,
        "deterministic": True,
        "project_dir": str(project_dir),
    }
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg_data, sort_keys=False), encoding="utf-8")
    return {
        "weights_path": weights_path,
        "sha": sha,
        "ds_dir": ds_dir,
        "ds_yaml": ds_yaml,
        "project_dir": project_dir,
        "cfg_data": cfg_data,
        "cfg_path": cfg_path,
    }


def test_invalid_yaml_or_schema_rejected(tmp_path: Path) -> None:
    fx = _create_fixture_workspace(tmp_path)

    bad_syntax = tmp_path / "bad_syntax.yaml"
    bad_syntax.write_text("imgsz: [unclosed\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid YAML"):
        tr.load_training_config(bad_syntax)

    missing_key = dict(fx["cfg_data"])
    missing_key.pop("epochs")
    missing_path = tmp_path / "missing_key.yaml"
    missing_path.write_text(yaml.safe_dump(missing_key), encoding="utf-8")
    with pytest.raises(ValueError, match="Missing required config keys"):
        tr.load_training_config(missing_path)

    bad_imgsz = dict(fx["cfg_data"], imgsz=500)
    bad_imgsz_path = tmp_path / "bad_imgsz.yaml"
    bad_imgsz_path.write_text(yaml.safe_dump(bad_imgsz), encoding="utf-8")
    with pytest.raises(ValueError, match="multiple of 32"):
        tr.load_training_config(bad_imgsz_path)


def test_missing_checkpoint_and_wrong_sha256_rejected(tmp_path: Path) -> None:
    fx = _create_fixture_workspace(tmp_path)

    missing_ckpt_cfg = dict(
        fx["cfg_data"], model_checkpoint=str(tmp_path / "missing.pt")
    )
    p1 = tmp_path / "missing_ckpt.yaml"
    p1.write_text(yaml.safe_dump(missing_ckpt_cfg), encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="checkpoint"):
        tr.execute_training(p1, "E1_test", dry_run=True, gpu_inspector=_fake_gpu_info)

    wrong_sha_cfg = dict(fx["cfg_data"], expected_checkpoint_sha256="0" * 64)
    p2 = tmp_path / "wrong_sha.yaml"
    p2.write_text(yaml.safe_dump(wrong_sha_cfg), encoding="utf-8")
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        tr.execute_training(p2, "E1_test", dry_run=True, gpu_inspector=_fake_gpu_info)


def test_missing_dataset_yaml_and_invalid_split_path_rejected(tmp_path: Path) -> None:
    fx = _create_fixture_workspace(tmp_path)

    missing_ds_cfg = dict(fx["cfg_data"], dataset_yaml=str(tmp_path / "nope.yaml"))
    p1 = tmp_path / "missing_ds.yaml"
    p1.write_text(yaml.safe_dump(missing_ds_cfg), encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="Dataset YAML not found"):
        tr.execute_training(p1, "E1_test", dry_run=True, gpu_inspector=_fake_gpu_info)

    bad_split_yaml = fx["ds_dir"] / "bad_split.yaml"
    bad_split_yaml.write_text(
        yaml.safe_dump(
            {
                "path": str(fx["ds_dir"]),
                "train": "images/does_not_exist",
                "val": "images/val",
                "names": {0: "longitudinal_crack"},
            }
        ),
        encoding="utf-8",
    )
    p2 = tmp_path / "bad_split_cfg.yaml"
    p2.write_text(
        yaml.safe_dump(dict(fx["cfg_data"], dataset_yaml=str(bad_split_yaml))),
        encoding="utf-8",
    )
    with pytest.raises(FileNotFoundError, match="train split path does not exist"):
        tr.execute_training(p2, "E1_test", dry_run=True, gpu_inspector=_fake_gpu_info)


def test_internal_test_rejected_as_training_input(tmp_path: Path) -> None:
    fx = _create_fixture_workspace(tmp_path)

    p_split = tmp_path / "cfg_test_split.yaml"
    p_split.write_text(
        yaml.safe_dump(dict(fx["cfg_data"], train_split="test")), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="internal_test/test"):
        tr.execute_training(
            p_split, "E1_test", dry_run=True, gpu_inspector=_fake_gpu_info
        )

    leaked_ds_yaml = fx["ds_dir"] / "leaked.yaml"
    leaked_ds_yaml.write_text(
        yaml.safe_dump(
            {
                "path": str(fx["ds_dir"]),
                "train": "images/internal_test",
                "val": "images/val",
                "names": {0: "longitudinal_crack"},
            }
        ),
        encoding="utf-8",
    )
    p_path = tmp_path / "cfg_leaked_path.yaml"
    p_path.write_text(
        yaml.safe_dump(dict(fx["cfg_data"], dataset_yaml=str(leaked_ds_yaml))),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="internal_test/test"):
        tr.execute_training(
            p_path, "E1_test", dry_run=True, gpu_inspector=_fake_gpu_info
        )


def test_existing_experiment_and_baseline_collision_prevented(tmp_path: Path) -> None:
    fx = _create_fixture_workspace(tmp_path)

    existing_exp = fx["project_dir"] / "E1_baseline_finetune"
    existing_exp.mkdir(parents=True)
    with pytest.raises(FileExistsError, match="already exists"):
        tr.execute_training(
            fx["cfg_path"],
            "E1_baseline_finetune",
            dry_run=True,
            gpu_inspector=_fake_gpu_info,
        )

    collision_cfg = dict(fx["cfg_data"], project_dir=str(fx["weights_path"].parent))
    p_col = tmp_path / "collision.yaml"
    p_col.write_text(yaml.safe_dump(collision_cfg), encoding="utf-8")
    with pytest.raises(ValueError, match="baseline checkpoint directory"):
        tr.execute_training(
            p_col, "E1_baseline_finetune", dry_run=True, gpu_inspector=_fake_gpu_info
        )


def test_dry_run_does_not_start_training_or_create_files(tmp_path: Path) -> None:
    fx = _create_fixture_workspace(tmp_path)
    called = False

    def _forbidden_trainer(_weights: Path) -> Any:
        nonlocal called
        called = True
        raise AssertionError("Trainer must never be invoked during dry-run")

    printed: list[str] = []
    result = tr.execute_training(
        fx["cfg_path"],
        "E1_baseline_finetune",
        dry_run=True,
        trainer_factory=_forbidden_trainer,
        gpu_inspector=_fake_gpu_info,
        output_fn=printed.append,
    )

    assert not called
    assert result["status"] == "dry_run_ok"
    assert result["baseline_sha256"] == fx["sha"]
    assert not fx["project_dir"].exists()
    assert any("[DRY-RUN]" in line for line in printed)


def test_cuda_unavailable_raises_clear_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fx = _create_fixture_workspace(tmp_path)
    monkeypatch.setattr(tr.torch.cuda, "is_available", lambda: False)

    with pytest.raises(RuntimeError, match="torch.cuda.is_available\\(\\) is False"):
        tr.execute_training(fx["cfg_path"], "E1_no_cuda", dry_run=True)


def test_mocked_training_writes_metadata_and_preserves_baseline(tmp_path: Path) -> None:
    fx = _create_fixture_workspace(tmp_path)
    captured_kwargs: dict[str, Any] = {}

    class _FakeYOLO:
        def __init__(self, weights_path: Path) -> None:
            self.weights_path = weights_path

        def train(self, **kwargs: Any) -> None:
            captured_kwargs.update(kwargs)
            out_weights = Path(kwargs["project"]) / kwargs["name"] / "weights"
            out_weights.mkdir(parents=True, exist_ok=True)
            (out_weights / "best.pt").write_bytes(b"new-finetuned-weights")

    result = tr.execute_training(
        fx["cfg_path"],
        "E1_baseline_finetune",
        dry_run=False,
        trainer_factory=_FakeYOLO,
        gpu_inspector=_fake_gpu_info,
        output_fn=lambda _msg: None,
    )

    exp_dir = fx["project_dir"] / "E1_baseline_finetune"
    meta_path = exp_dir / "experiment_metadata.json"
    resolved_cfg_path = exp_dir / "resolved_config.yaml"
    log_path = exp_dir / "training.log"

    assert result["status"] == "completed"
    assert meta_path.is_file()
    assert resolved_cfg_path.is_file()
    assert log_path.is_file()
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["baseline_sha256"] == fx["sha"]
    assert meta["trained_weights_path"] == str(exp_dir / "weights" / "best.pt")
    assert meta["resolved_dataset_yaml"] == str(exp_dir / "resolved_dataset.yaml")
    assert captured_kwargs["data"] == str(exp_dir / "resolved_dataset.yaml")
    assert captured_kwargs["imgsz"] == 512
    assert captured_kwargs["batch"] == 2
    assert captured_kwargs["exist_ok"] is True
    assert tr.compute_file_sha256(fx["weights_path"]) == fx["sha"]


def test_write_resolved_dataset_yaml_resolves_dot_path_and_excludes_test(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fx = _create_fixture_workspace(tmp_path)
    orig_sha = tr.compute_file_sha256(fx["ds_yaml"])

    other_cwd = tmp_path / "unrelated_cwd"
    other_cwd.mkdir()
    monkeypatch.chdir(other_cwd)

    out_yaml = fx["project_dir"] / "E1_baseline_finetune_r2" / "resolved_dataset.yaml"
    written_path, payload = tr.write_resolved_dataset_yaml(
        fx["ds_yaml"],
        out_yaml,
        train_split="train",
        val_split="val",
    )

    assert written_path == out_yaml
    assert out_yaml.is_file()
    assert Path(payload["path"]).is_absolute()
    assert Path(payload["path"]).resolve() == fx["ds_dir"].resolve()
    assert payload["train"] == "images/train"
    assert payload["val"] == "images/val"
    assert "test" not in payload
    assert "internal_test" not in payload
    assert list(payload["names"].values()) == [
        "longitudinal_crack",
        "transverse_crack",
        "alligator_crack",
        "pothole",
    ]
    assert tr.compute_file_sha256(fx["ds_yaml"]) == orig_sha


def test_resolved_dataset_rejects_missing_empty_or_escaping_splits(
    tmp_path: Path,
) -> None:
    fx = _create_fixture_workspace(tmp_path)
    outside_dir = tmp_path / "outside_train"
    outside_dir.mkdir()
    (outside_dir / "escape.jpg").write_bytes(b"fake")

    escape_yaml = fx["ds_dir"] / "escape.yaml"
    escape_yaml.write_text(
        yaml.safe_dump(
            {
                "path": ".",
                "train": "../outside_train",
                "val": "images/val",
                "names": {0: "longitudinal_crack"},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="escapes dataset root"):
        tr.validate_dataset_and_splits(
            escape_yaml, train_split="train", val_split="val"
        )

    # Remove val images -> empty val split must fail clearly
    for item in (fx["ds_dir"] / "images" / "val").iterdir():
        item.unlink()
    with pytest.raises(ValueError, match="contains no image files"):
        tr.validate_dataset_and_splits(
            fx["ds_yaml"], train_split="train", val_split="val"
        )

    # Missing train directory must fail clearly
    missing_train_yaml = fx["ds_dir"] / "missing_train.yaml"
    missing_train_yaml.write_text(
        yaml.safe_dump(
            {
                "path": ".",
                "train": "images/nonexistent",
                "val": "images/val",
                "names": {0: "longitudinal_crack"},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(FileNotFoundError, match="train split path does not exist"):
        tr.validate_dataset_and_splits(
            missing_train_yaml, train_split="train", val_split="val"
        )


def test_build_and_validate_e2_pothole_oversampled_manifest(tmp_path: Path) -> None:
    fx = _create_fixture_workspace(tmp_path)
    pothole_img = fx["ds_dir"] / "images" / "train" / "pothole_train.jpg"
    pothole_lbl = fx["ds_dir"] / "labels" / "train" / "pothole_train.txt"
    pothole_img.write_bytes(b"fake-jpg-pothole")
    pothole_lbl.write_text("3 0.5 0.5 0.1 0.1\n0 0.2 0.2 0.1 0.1\n", encoding="utf-8")

    manifest_out = tmp_path / "manifests" / "e2_train.txt"
    stats = e2m.build_pothole_oversampled_manifest(fx["ds_yaml"], manifest_out)

    assert stats["train_unique_images"] == 2
    assert stats["target_class_images"] == 1
    assert stats["total_entries"] == 3
    assert stats["duplicate_entries"] == 1

    lines = manifest_out.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3
    assert lines.count(str(pothole_img.resolve())) == 2
    assert all(
        "internal_test" not in ln and "\\val\\" not in ln and "/val/" not in ln
        for ln in lines
    )

    val_stats = tr.validate_train_manifest(
        manifest_out,
        expected_train_dir=fx["ds_dir"] / "images" / "train",
        dataset_root=fx["ds_dir"],
    )
    assert val_stats["total_entries"] == 3
    assert val_stats["unique_entries"] == 2
    assert val_stats["duplicate_entries"] == 1


def test_train_manifest_rejects_val_internal_test_or_missing_files(
    tmp_path: Path,
) -> None:
    fx = _create_fixture_workspace(tmp_path)
    train_dir = fx["ds_dir"] / "images" / "train"

    bad_val = tmp_path / "bad_val.txt"
    bad_val.write_text(
        str((fx["ds_dir"] / "images" / "val" / "sample_val.jpg").resolve()) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="escapes train split directory"):
        tr.validate_train_manifest(
            bad_val, expected_train_dir=train_dir, dataset_root=fx["ds_dir"]
        )

    bad_test = tmp_path / "bad_test.txt"
    bad_test.write_text(
        str((fx["ds_dir"] / "images" / "internal_test" / "sample_test.jpg").resolve())
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="escapes train split directory"):
        tr.validate_train_manifest(
            bad_test, expected_train_dir=train_dir, dataset_root=fx["ds_dir"]
        )

    missing_img = tmp_path / "missing_img.txt"
    missing_img.write_text(
        str((train_dir / "ghost.jpg").resolve()) + "\n", encoding="utf-8"
    )
    with pytest.raises(FileNotFoundError, match="image missing"):
        tr.validate_train_manifest(
            missing_img, expected_train_dir=train_dir, dataset_root=fx["ds_dir"]
        )

    no_lbl_img = train_dir / "nolabel.jpg"
    no_lbl_img.write_bytes(b"jpg")
    missing_lbl = tmp_path / "missing_lbl.txt"
    missing_lbl.write_text(str(no_lbl_img.resolve()) + "\n", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="label `.txt` missing"):
        tr.validate_train_manifest(
            missing_lbl, expected_train_dir=train_dir, dataset_root=fx["ds_dir"]
        )


def test_e2_config_dry_run_and_resolved_yaml_with_manifest(tmp_path: Path) -> None:
    fx = _create_fixture_workspace(tmp_path)
    manifest_out = tmp_path / "manifests" / "e2_train.txt"
    e2m.build_pothole_oversampled_manifest(fx["ds_yaml"], manifest_out)

    e2_cfg_path = tmp_path / "e2_config.yaml"
    e2_cfg = dict(
        fx["cfg_data"],
        train_manifest=str(manifest_out),
        freeze=10,
        lr0=0.00025,
    )
    e2_cfg_path.write_text(yaml.safe_dump(e2_cfg, sort_keys=False), encoding="utf-8")

    dry_res = tr.execute_training(
        e2_cfg_path,
        "E2_pothole_backbone_freeze",
        dry_run=True,
        gpu_inspector=_fake_gpu_info,
        output_fn=lambda _msg: None,
    )
    assert dry_res["status"] == "dry_run_ok"
    assert dry_res["hyperparameters"]["freeze"] == 10
    assert dry_res["hyperparameters"]["lr0"] == 0.00025
    assert dry_res["train_manifest_stats"]["total_entries"] == 1
    assert not fx["project_dir"].exists()

    resolved_yaml, reread = tr.write_resolved_dataset_yaml(
        fx["ds_yaml"],
        tmp_path / "resolved_e2.yaml",
        train_split="train",
        val_split="val",
        train_manifest_path=manifest_out,
    )
    assert resolved_yaml.is_file()
    assert reread["train"] == str(manifest_out.resolve())
    assert reread["val"] == "images/val"
    assert "test" not in reread and "internal_test" not in reread

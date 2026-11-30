from pathlib import Path

from shm.export_onnx import export_iforest_onnx


def test_export_iforest(tmp_path: Path):
    out = export_iforest_onnx(tmp_path / "iforest.onnx")
    assert out.exists()
    assert out.stat().st_size > 0

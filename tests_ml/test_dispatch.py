"""Unified dispatch: transliterate(id, text) resolves map ids via the
engine and model ids via the ML layer (lazy, optional extra)."""

from __future__ import annotations

from pathlib import Path

import yaml

from interscript import transliterate


def _index_file(tmp_path: Path, zip_path: Path) -> str:
    import hashlib

    index = {
        "version": 1,
        "models": {
            "tiny-1.0": {
                "task": "translit",
                "precision": "fp32",
                "filename": zip_path.name,
                "url": f"file://{zip_path}",
                "sha256": hashlib.sha256(zip_path.read_bytes()).hexdigest(),
                "size": zip_path.stat().st_size,
            }
        },
    }
    path = tmp_path / "models.yaml"
    path.write_text(yaml.safe_dump(index), encoding="utf-8")
    return str(path)


def test_transliterate_routes_model_id_through_ml_layer(tmp_path: Path) -> None:
    from interscript.ml import Model
    from tests_ml.helpers import build_tiny_zip

    zip_path = build_tiny_zip(tmp_path / "channel" / "tiny.zip")
    index = _index_file(tmp_path, zip_path)

    expected = Model.load(zip_path).translate("he", max_len=4)
    got = transliterate("tiny-1.0", "he", index_url=index)
    assert isinstance(got, str)
    assert got == expected


def test_transliterate_unknown_id_still_raises_file_not_found(tmp_path: Path) -> None:
    from tests_ml.helpers import build_tiny_zip

    index = _index_file(tmp_path, build_tiny_zip(tmp_path / "channel" / "tiny.zip"))
    try:
        transliterate("no-such-map-9.9", "he", index_url=index)
        raise AssertionError("expected FileNotFoundError")
    except FileNotFoundError as e:
        assert "no-such-map-9.9" in str(e)


def test_transliterate_map_id_still_uses_engine(tmp_path: Path) -> None:
    import pytest

    from interscript import add_load_path

    maps = Path(__file__).resolve().parent.parent / "maps"
    if not maps.exists():
        pytest.skip("maps corpus not checked out")
    add_load_path(str(maps))
    out = transliterate("bgnpcgn-rus-cyrl-latn-2016", "Москва")
    assert isinstance(out, str) and out


def test_transliterate_routes_plane_model_id_through_plane_runtime(
    tmp_path: Path, monkeypatch
) -> None:
    """The model-id channel covers both artifact kinds a `rababa config:`
    model id can name: the plane runtime (`kind: plane`) and the IMF v1
    runtime (the case above)."""
    import hashlib
    import json
    import zipfile

    from tests_ml.test_plane import CLASSES, tiny_plane_graph

    graph = tiny_plane_graph()
    classes_json = json.dumps(CLASSES, ensure_ascii=False).encode("utf-8")
    zip_path = tmp_path / "channel" / "plane.zip"
    zip_path.parent.mkdir(parents=True)
    meta = (
        "id: plane-fixture-1.0\nprecision: fp32\nkind: plane\nk_passes: 2\n"
        f"members:\n  plane.onnx: {hashlib.sha256(graph).hexdigest()}\n"
        f"  classes.json: {hashlib.sha256(classes_json).hexdigest()}\n"
    )
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("metadata.yaml", meta)
        zf.writestr("plane.onnx", graph)
        zf.writestr("classes.json", classes_json)
    index = tmp_path / "models.yaml"
    index.write_text(
        yaml.safe_dump(
            {
                "version": 1,
                "models": {
                    "plane-fixture-1.0": {
                        "task": "diacritization",
                        "precision": "fp32",
                        "kind": "plane",
                        "filename": zip_path.name,
                        "url": f"file://{zip_path}",
                        "sha256": hashlib.sha256(zip_path.read_bytes()).hexdigest(),
                        "size": zip_path.stat().st_size,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("INTERSCRIPT_ML_CACHE", str(tmp_path / "cache"))
    assert transliterate("plane-fixture-1.0", "كتب", index_url=str(index)) == "كُتُبُ"

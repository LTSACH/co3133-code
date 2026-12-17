"""Check that every tutorial notebook is valid notebook JSON with teaching cells."""

import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
NOTEBOOKS = sorted((ROOT / "samples" / "classification").rglob("*.ipynb"))

EXPECTED = {
    "01_fundamentals": 6,
    "02_model_architecture": 3,
    "03_input_adapters": 5,
    "04_feature_encoders": 8,
    "05_feature_aggregation": 7,
    "06_classification_heads": 4,
    "07_experiments": 10,
}


def test_notebook_catalog_is_complete():
    assert NOTEBOOKS, "classification notebooks have not been generated"
    counts = {}
    for path in NOTEBOOKS:
        counts[path.parent.name] = counts.get(path.parent.name, 0) + 1
    assert counts == EXPECTED


def test_notebooks_are_json_and_not_empty():
    for path in NOTEBOOKS:
        book = json.loads(path.read_text(encoding="utf-8"))
        cells = book["cells"]
        assert cells, path.name
        sources = "\n".join("".join(cell["source"]) for cell in cells)
        assert "Learning objectives" in sources
        assert "Exercises" in sources
        assert "co3133" in sources


def test_code_cells_parse():
    for path in NOTEBOOKS:
        book = json.loads(path.read_text(encoding="utf-8"))
        for index, cell in enumerate(book["cells"]):
            if cell["cell_type"] != "code":
                continue
            source = "".join(cell["source"])
            try:
                ast.parse(source)
            except SyntaxError as exc:
                raise AssertionError(f"{path.name} cell {index}: {exc}") from exc

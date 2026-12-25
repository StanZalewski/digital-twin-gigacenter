"""Run the notebook, so it can not get out of date without anybody noticing."""
import json
from pathlib import Path

import matplotlib

NOTEBOOK = Path(__file__).parent.parent / "notebooks" / "part_B.ipynb"


def test_notebook_runs_and_the_live_twin_agrees(capsys):
    matplotlib.use("Agg")
    cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    names = {}
    for cell in cells:
        if cell["cell_type"] == "code":
            exec("".join(cell["source"]), names)
    assert "same versions: True" in capsys.readouterr().out
    assert names["difference"].max() < 1e-9

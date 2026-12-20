"""Run trusted project notebooks in separate processes without a Jupyter server."""

import os
import subprocess
import sys
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parent
FILES = [
    "감기담당.ipynb",
    "피부염담당.ipynb",
    "천식담당.ipynb",
    "눈병담당.ipynb",
]


def run(name):
    os.chdir(ROOT)
    os.environ["MPLBACKEND"] = "Agg"
    namespace = {"__name__": "__main__"}
    cells = json.loads(Path(name).read_text(encoding="utf8"))["cells"]
    for i, cell in enumerate(cells, 1):
        if cell["cell_type"] == "code":
            print(name, "cell", i, flush=True)
            exec(
                compile("".join(cell["source"]), f"{name} cell {i}", "exec"), namespace
            )


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] in FILES:
        run(sys.argv[1])
    elif len(sys.argv) == 1:
        for name in FILES:
            subprocess.run([sys.executable, str(ROOT / "run.py"), name], check=True)
    else:
        raise SystemExit("python run.py 또는 python run.py 질병담당.ipynb")

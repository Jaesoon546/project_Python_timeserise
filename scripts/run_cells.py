"""Execute a trusted project notebook in a fresh IPython process without TCP."""
import os
import re
import sys
from pathlib import Path

import nbformat
from IPython.core.interactiveshell import InteractiveShell


def execute(path):
    nb = nbformat.read(path, as_version=4)
    nbformat.validate(nb)
    shell = InteractiveShell.instance()
    count = 0
    for index, cell in enumerate(nb.cells):
        if cell.cell_type != "code" or not cell.source.strip():
            continue
        print(f"{path.name} cell {index}", flush=True)
        source = cell.source
        if os.environ.get("NHIS_AUDIT_CSV"):
            source = re.sub(r"(?m)^LOCAL_CSV *= *None *(?=#|$)",
                            "LOCAL_CSV = __import__('os').environ['NHIS_AUDIT_CSV'] ", source)
        shell.run_cell(source, store_history=False).raise_error()
        count += 1
    if not count:
        raise ValueError("empty notebook")
    print(f"Completed {count} code cells", flush=True)


if __name__ == "__main__":
    execute(Path(sys.argv[1]))

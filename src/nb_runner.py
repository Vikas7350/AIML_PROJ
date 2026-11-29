"""Helper utilities to construct and execute Jupyter notebooks deterministically."""

from __future__ import annotations

import asyncio
import os
import sys
import time
from pathlib import Path
import nbformat as nbf
from nbclient import NotebookClient

if sys.platform.startswith("win"):
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())


def md_cell(text: str):
    return nbf.v4.new_markdown_cell(text.strip() + "\n")


def code_cell(code: str):
    return nbf.v4.new_code_cell(code.strip() + "\n")


def build_and_run_notebook(
    cells: list,
    out_path: Path,
    workdir: Path,
    timeout: int = 900,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    mpl_dir = workdir / ".cache" / "matplotlib"
    mpl_dir.mkdir(parents=True, exist_ok=True)
    os.environ["MPLCONFIGDIR"] = str(mpl_dir)
    os.environ["IPYTHONDIR"] = str(workdir / ".cache" / "ipython")

    nb = nbf.v4.new_notebook(cells=cells)
    nb["metadata"]["kernelspec"] = {
        "display_name": "Python 3 (.venv)",
        "language": "python",
        "name": "python3",
    }
    nb["metadata"]["language_info"] = {"name": "python", "version": "3.10"}

    client = NotebookClient(
        nb,
        timeout=timeout,
        kernel_name="python3",
        resources={"metadata": {"path": str(workdir)}},
    )
    with client.setup_kernel():
        exec_count = 0
        for idx, cell in enumerate(nb.cells):
            if cell.cell_type == "code":
                t0 = time.time()
                client.execute_cell(cell, idx, execution_count=exec_count + 1)
                exec_count += 1
                print(f"[{out_path.name}] Cell {idx}/{len(nb.cells)-1} finished in {time.time()-t0:.1f}s", flush=True)

    with open(out_path, "w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"Executed and saved: {out_path} ({len(nb.cells)} cells)", flush=True)

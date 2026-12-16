"""Execute each multiclass walkthrough in an isolated working directory."""
import json
from pathlib import Path
import sys

import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager
from jupyter_client.kernelspec import KernelSpecManager
import pytest


@pytest.mark.slow
@pytest.mark.parametrize("name", [
    "binary_with_multiclass.ipynb", "multiclass_usage.ipynb", "k20_usage.ipynb",
])
def test_example_notebook_executes(name, tmp_path, monkeypatch):
    source = Path(__file__).resolve().parents[1] / "examples" / name
    notebook = nbformat.read(source, as_version=4)
    nbformat.validate(notebook)
    # A local kernelspec points at the test interpreter, never a user's global
    # Jupyter kernel. The example must work outside the repository directory.
    root = tmp_path / "kernels"
    kernel = root / "calibration-test"
    kernel.mkdir(parents=True)
    (kernel / "kernel.json").write_text(json.dumps({
        "argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
        "display_name": "Calibration test", "language": "python",
    }))
    for variable, folder in (("IPYTHONDIR", "ipython"), ("MPLCONFIGDIR", "matplotlib"),
                             ("JUPYTER_RUNTIME_DIR", "jupyter")):
        monkeypatch.setenv(variable, str(tmp_path / folder))
    monkeypatch.setenv("MPLBACKEND", "Agg")
    manager = KernelManager(kernel_name="calibration-test",
                            kernel_spec_manager=KernelSpecManager(kernel_dirs=[str(root)]))
    try:
        executed = NotebookClient(notebook, km=manager, timeout=240,
                                  resources={"metadata": {"path": str(tmp_path)}}).execute()
    finally:
        if manager.has_kernel:
            manager.shutdown_kernel(now=True)
        manager.cleanup_resources()
    code_cells = [cell for cell in executed.cells if cell.cell_type == "code"]
    assert code_cells and all(cell.execution_count is not None for cell in code_cells)
    assert not any(output.output_type == "error" for cell in code_cells for output in cell.outputs)
    assert any("image/png" in output.get("data", {})
               for cell in code_cells for output in cell.outputs)
    # Retain a temporary executed artifact for inspection without mutating the
    # notebook shipped in the repository during ordinary test runs.
    nbformat.write(executed, tmp_path / "executed.ipynb")

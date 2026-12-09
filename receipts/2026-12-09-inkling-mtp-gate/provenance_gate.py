"""wFK: the mlx_provenance line for the probes beside this file, from the lab copy of mlx_provenance.py next to them
or from the repo's scripts/ (when they run from receipts/<dir>/)."""
import importlib.util
from pathlib import Path


def provenance():
    """The provenance line for this interpreter; exits 3 when the loaded binaries are not the installed wheel's."""
    here = Path(__file__).resolve()
    for path in (here.parent / "mlx_provenance.py", here.parents[2] / "scripts" / "mlx_provenance.py"):
        if path.is_file():
            spec = importlib.util.spec_from_file_location("mlx_provenance", path)
            assert spec is not None and spec.loader is not None, path
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return module.require_match()
    raise SystemExit("mlx_provenance.py not found beside this file or in the repo's scripts/")

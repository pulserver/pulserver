"""Import of a reconstruction plugin file."""

from __future__ import annotations

__all__ = ["load_recon_plugin"]

import importlib.util
import sys
from pathlib import Path

from .._site_packages import manifest
from .plugin import ReconPlugin


def load_recon_plugin(path: Path | str) -> ReconPlugin:
    """Import a reconstruction plugin file and return its module-level ``PLUGIN`` instance.

    The module is registered as ``pulserver_recon_<file stem>``; loading another
    file with the same stem replaces it.

    Parameters
    ----------
    path : Path or str
        Python file defining ``PLUGIN``.

    Returns
    -------
    ReconPlugin
        The module's ``PLUGIN``.

    Raises
    ------
    ValueError
        If the file defines no module-level ``PLUGIN``, or one that is not a
        :class:`ReconPlugin`.

    Examples
    --------
    >>> import tempfile
    >>> from pathlib import Path
    >>> import pulserver.recon as recon
    >>> lines = [
    ...     "import pulserver.recon as recon",
    ...     "class Null(recon.ReconPlugin):",
    ...     "    def recon(self, context, branch, data):",
    ...     "        return None",
    ...     "PLUGIN = Null()",
    ... ]
    >>> source = chr(10).join(lines)
    >>> with tempfile.TemporaryDirectory() as folder:
    ...     path = Path(folder) / "null_plugin.py"
    ...     _ = path.write_text(source)
    ...     plugin = recon.load_recon_plugin(path)
    >>> type(plugin).__name__
    'Null'
    """
    path = Path(path)
    dependencies = manifest(path)
    name = f"pulserver_recon_{path.stem}"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    plugin = getattr(module, "PLUGIN", None)
    if not isinstance(plugin, ReconPlugin):
        raise ValueError(f"{path} defines no module-level PLUGIN reconstruction")
    plugin._dependency_manifest = dependencies
    return plugin

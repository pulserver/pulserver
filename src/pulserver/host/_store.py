"""Store of generated and imported designs: one directory per scan, each design in it named by a hash of its inputs."""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import secrets
import shutil
import tarfile
import tempfile
import time
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

#: Hexadecimal digits of a design identifier: 72 bits, three 24-bit integers,
#: each held exactly by a float32.
ID_DIGITS = 18
#: The file of a design directory that records what the design depends on.
MANIFEST = "manifest.json"
#: Largest bundle a store receives, in bytes, compressed or not.
BUNDLE_LIMIT = 1 << 31
# What design_identity returns; nothing else names a design directory.
_IDENTITY = re.compile(r"[0-9a-f]{64}")
# A stage older than this is left by a process that ended mid-design.
_STALE_STAGE = 3600.0
# A scan used more recently than this may be playing or reconstructing.
_IN_USE = 86400.0


def design_identity(
    plugin: str,
    limits: Mapping[str, Any],
    values: Mapping[str, Any],
    source: str = "",
) -> str:
    """Return the SHA-256, in hexadecimal, of everything a design depends on.

    ``plugin`` is the scanner-sequence plugin, empty for an imported chain;
    ``limits`` the scanner limits, conversion options and check limits;
    ``values`` the resolved protocol, prescription included, or what
    identifies an imported chain; ``source`` a digest of the code that
    designs, or that checks and converts an imported chain. Independent of
    mapping order.
    """
    canonical = json.dumps(
        {
            "plugin": plugin,
            "limits": dict(limits),
            "values": dict(values),
            "source": source,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode()).hexdigest()


def design_id(identity: str) -> str:
    """Return the identifier of a design: the first ``ID_DIGITS`` digits of its identity.

    Parameters
    ----------
    identity : str
        SHA-256 of what the design depends on, in hexadecimal.

    Returns
    -------
    str
        18 hexadecimal digits; the identifier a series header carries as three
        24-bit integers.

    Examples
    --------
    >>> from pulserver.host import design_id
    >>> design_id("0123456789abcdef" * 4)
    '0123456789abcdef01'
    """
    return identity[:ID_DIGITS]


def _umask() -> int:
    """Return the process umask, without leaving it changed."""
    mask = os.umask(0o022)
    os.umask(mask)
    return mask


class DesignStore:
    """Immutable design directories of one scan under ``<root>/<scan>/<id>/``.

    The store root contains one directory per scan. Reconstruction
    identifies a series' design using the scan name and the design
    identifier in the MRD header. Each design directory contains the
    Pulseq sequence chain, IR cache and ``MANIFEST``. Committing one
    design removes the other designs for that scan.

    Parameters
    ----------
    root : Path | str
        Directory of scan directories; created if absent.
    scan : str
        Scan directory name, a single path component not beginning with ``.``.

    Raises
    ------
    ValueError
        If the scan name is not a valid single directory name.

    Notes
    -----
    - A design is written in a staging directory and published by renaming it;
      readers observe only complete designs. Concurrent commits of the same
      design retain one directory.
    - A design setting ``EnablePmc`` is published with an empty motion-correction
      pose file, ``<root>/<scan>/motion.buf``.

    Examples
    --------
    >>> import tempfile
    >>> from pulserver.host import DesignStore
    >>> root = tempfile.TemporaryDirectory()
    >>> store = DesignStore(root.name, "scan")
    >>> identity = "ab" * 32
    >>> staged = store.stage()
    >>> _ = (staged / "sequence.seq").write_text("[VERSION]")
    >>> design = store.commit(identity, staged, {"plugin": "demo"})
    >>> design
    'ababababababababab'
    >>> store.find(identity) == design, list(store) == [design]
    (True, True)
    >>> bundle = store.pack(design)
    >>> DesignStore(root.name, "copy").receive(bundle, design) == design
    True
    >>> root.cleanup()
    """

    def __init__(self, root: Path | str, scan: str) -> None:
        if not _flat(str(scan)):
            raise ValueError(f"a scan is named by one directory name, not {scan!r}")
        self.root = Path(root)
        self.scan = str(scan)
        self.path = self.root / self.scan
        self.path.mkdir(parents=True, exist_ok=True)

    def directory(self, design: str) -> Path:
        """Return the directory of a design, whether or not it exists.

        Parameters
        ----------
        design : str
            Design identifier.

        Returns
        -------
        Path

        Examples
        --------
        >>> import tempfile
        >>> from pulserver.host import DesignStore
        >>> root = tempfile.TemporaryDirectory()
        >>> DesignStore(root.name, "scan").directory("0123").parts[-2:]
        ('scan', '0123')
        >>> root.cleanup()
        """
        return self.path / design

    def find(self, identity: str) -> str | None:
        """Find a stored design by identity and return its identifier.

        A successful lookup updates the design's last-use time for :func:`prune`.

        Parameters
        ----------
        identity : str
            SHA-256 design identity, from ``design_identity``.

        Returns
        -------
        str or None

        Raises
        ------
        ValueError
            If the identifier's directory contains a different design identity.

        Examples
        --------
        >>> import tempfile
        >>> from pulserver.host import DesignStore
        >>> root = tempfile.TemporaryDirectory()
        >>> store = DesignStore(root.name, "scan")
        >>> identity = "ab" * 32
        >>> staged = store.stage()
        >>> _ = (staged / "sequence.seq").write_text("[VERSION]")
        >>> design = store.commit(identity, staged, {})
        >>> store.find(identity) == design
        True
        >>> store.find("cd" * 32) is None
        True
        >>> root.cleanup()
        """
        design = design_id(identity)
        manifest = self.path / design / MANIFEST
        if not manifest.is_file():
            return None
        if json.loads(manifest.read_text()).get("identity") != identity:
            raise ValueError(
                f"design {design} holds another design with the same identifier"
            )
        os.utime(manifest)
        return design

    def manifest(self, design: str) -> dict[str, Any]:
        """Return a stored design's manifest.

        Parameters
        ----------
        design : str
            Design identifier.

        Returns
        -------
        dict
            The manifest as written by :meth:`commit`: the caller's entries,
            ``id``, ``identity`` and the SHA-256 of each file under ``files``.

        Raises
        ------
        FileNotFoundError
            If the store holds no design with this identifier.

        Examples
        --------
        >>> import tempfile
        >>> from pulserver.host import DesignStore
        >>> root = tempfile.TemporaryDirectory()
        >>> store = DesignStore(root.name, "scan")
        >>> identity = "ab" * 32
        >>> staged = store.stage()
        >>> _ = (staged / "sequence.seq").write_text("[VERSION]")
        >>> design = store.commit(identity, staged, {})
        >>> sorted(store.manifest(design)["files"])
        ['sequence.seq']
        >>> root.cleanup()
        """
        path = self.path / design / MANIFEST
        if not path.is_file():
            raise FileNotFoundError(f"no design {design} in {self.path}")
        return json.loads(path.read_text())

    def stage(self) -> Path:
        """Create an empty directory to write a design into.

        Returns
        -------
        Path
            A fresh directory in the scan's directory, hidden by its name until
            :meth:`commit` renames it.

        Examples
        --------
        >>> import tempfile
        >>> from pulserver.host import DesignStore
        >>> root = tempfile.TemporaryDirectory()
        >>> store = DesignStore(root.name, "scan")
        >>> staged = store.stage()
        >>> staged.is_dir(), list(store)
        (True, [])
        >>> root.cleanup()
        """
        return Path(tempfile.mkdtemp(prefix=".stage-", dir=self.path))

    def commit(self, identity: str, staged: Path, manifest: Mapping[str, Any]) -> str:
        """Publish a staged design and return its identifier.

        The manifest records the identity, identifier and SHA-256 digest of
        each staged regular file. If another process has committed the same
        design, discard the stage and retain that design directory. Remove
        the scan's other designs.

        Parameters
        ----------
        identity : str
            SHA-256 design identity, from ``design_identity``.
        staged : Path
            Staging directory from :meth:`stage`, containing the design files.
        manifest : Mapping
            Additional manifest entries besides ``id``, ``identity`` and ``files``.

        Returns
        -------
        str
            Design identifier.

        Examples
        --------
        >>> import tempfile
        >>> from pulserver.host import DesignStore
        >>> root = tempfile.TemporaryDirectory()
        >>> store = DesignStore(root.name, "scan")
        >>> identity = "ab" * 32
        >>> staged = store.stage()
        >>> _ = (staged / "sequence.seq").write_text("[VERSION]")
        >>> design = store.commit(identity, staged, {})
        >>> len(design), staged.exists()
        (18, False)
        >>> root.cleanup()
        """
        design = design_id(identity)
        files = {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(staged.iterdir())
            if path.is_file() and not path.is_symlink()
        }
        record = {**manifest, "id": design, "identity": identity, "files": files}
        (staged / MANIFEST).write_text(json.dumps(record, indent=2))
        published = self._publish(identity, staged)
        for other in self:
            if other != published:
                shutil.rmtree(self.path / other, ignore_errors=True)
        return published

    def pack(self, design: str) -> bytes:
        """Return a stored design as a bundle: a gzip-compressed tar of its files.

        The bundle holds each file of the design directory under its name, the
        manifest among them, and each symbolic link as a link.

        Parameters
        ----------
        design : str
            Design identifier.

        Returns
        -------
        bytes

        Raises
        ------
        FileNotFoundError
            If the store holds no design with this identifier.

        Examples
        --------
        >>> import tempfile
        >>> from pulserver.host import DesignStore
        >>> root = tempfile.TemporaryDirectory()
        >>> store = DesignStore(root.name, "scan")
        >>> identity = "ab" * 32
        >>> staged = store.stage()
        >>> _ = (staged / "sequence.seq").write_text("[VERSION]")
        >>> design = store.commit(identity, staged, {})
        >>> bundle = store.pack(design)
        >>> bundle.startswith(bytes([0x1F, 0x8B]))
        True
        >>> root.cleanup()
        """
        self.manifest(design)
        buffer = io.BytesIO()
        with tarfile.open(fileobj=buffer, mode="w:gz", compresslevel=1) as bundle:
            for path in sorted((self.path / design).iterdir()):
                bundle.add(path, arcname=path.name, recursive=False)
        return buffer.getvalue()

    def receive(self, bundle: bytes, design: str | None = None) -> str:
        """Verify and store a design bundle, returning its identifier.

        The manifest must specify a SHA-256 identity and its corresponding
        identifier, matching ``design`` if supplied. Every regular file must
        be listed with its SHA-256 digest, and symbolic links must each reference
        a file within the bundle. Storage occurs after verification; an existing
        copy of the same design is retained.

        Parameters
        ----------
        bundle : bytes
            Bundle from :meth:`~pulserver.host.DesignStore.pack`.
        design : str, default=None
            Required design identifier, if specified.

        Returns
        -------
        str
            Design identifier.

        Raises
        ------
        ValueError
            If the bundle is malformed, its identifier does not match the
            expected design, or a file differs from its manifest.

        Examples
        --------
        >>> import tempfile
        >>> from pulserver.host import DesignStore
        >>> root = tempfile.TemporaryDirectory()
        >>> store = DesignStore(root.name, "scan")
        >>> identity = "ab" * 32
        >>> staged = store.stage()
        >>> _ = (staged / "sequence.seq").write_text("[VERSION]")
        >>> design = store.commit(identity, staged, {})
        >>> copy = DesignStore(root.name, "copy")
        >>> copy.receive(store.pack(design), design) == design
        True
        >>> root.cleanup()
        """
        files, links = _read_bundle(bundle)
        try:
            manifest = json.loads(files[MANIFEST])
        except (KeyError, ValueError):
            raise ValueError("the bundle holds no manifest") from None
        identity = manifest.get("identity")
        if (
            not isinstance(identity, str)
            or not _IDENTITY.fullmatch(identity)
            or manifest.get("id") != design_id(identity)
        ):
            raise ValueError("the bundle's manifest names no design")
        if design is not None and design_id(identity) != design:
            raise ValueError(
                f"the bundle holds design {design_id(identity)}, not {design}"
            )
        recorded = manifest.get("files")
        if not isinstance(recorded, dict) or set(recorded) != set(files) - {MANIFEST}:
            raise ValueError("the bundle's files are not those its manifest records")
        for name, content in files.items():
            if (
                name != MANIFEST
                and hashlib.sha256(content).hexdigest() != recorded[name]
            ):
                raise ValueError(f"{name} differs from the manifest of its bundle")
        for name, target in links.items():
            if target not in files:
                raise ValueError(f"{name} links to {target!r}, which the bundle lacks")
        staged = self.stage()
        try:
            for name, content in files.items():
                (staged / name).write_bytes(content)
            for name, target in links.items():
                (staged / name).symlink_to(target)
            return self._publish(identity, staged)
        except BaseException:
            self.discard(staged)
            raise

    def _publish(self, identity: str, staged: Path) -> str:
        design = design_id(identity)
        # A design exists to be read by something other than what wrote it --
        # on a scanner the reconstruction runs as another user than the design
        # service -- and tempfile.mkdtemp() makes the stage private. Publish it
        # as an ordinary mkdir would, and let a site that wants the store
        # private say so with its umask.
        staged.chmod(0o777 & ~_umask())
        try:
            staged.replace(self.path / design)
        except OSError:
            self.discard(staged)
            if self.find(identity) is None:
                raise
        # The scan opens its pose file once, as it starts, before any series
        # is reconstructed: it has to be there with the design.
        from ..proxy._motion import prepare

        prepare(self.path, self.path / design / "sequence.seq")
        return design

    @staticmethod
    def discard(staged: Path) -> None:
        """Remove a staged directory, whether or not it exists.

        Parameters
        ----------
        staged : Path
            Directory from :meth:`stage`.

        Examples
        --------
        >>> import tempfile
        >>> from pulserver.host import DesignStore
        >>> root = tempfile.TemporaryDirectory()
        >>> store = DesignStore(root.name, "scan")
        >>> staged = store.stage()
        >>> store.discard(staged)
        >>> staged.exists()
        False
        >>> root.cleanup()
        """
        shutil.rmtree(staged, ignore_errors=True)

    def __iter__(self) -> Iterator[str]:
        """Yield the identifier of every design of the scan."""
        for manifest in sorted(self.path.glob(f"*/{MANIFEST}")):
            if not manifest.parent.name.startswith("."):
                yield manifest.parent.name


def new_scan(now: float | None = None) -> str:
    """Return a name for a new scan directory: its time, then a random suffix."""
    stamp = time.strftime("%Y%m%dT%H%M%S", time.localtime(now))
    return f"{stamp}-{secrets.token_hex(3)}"


def find_scan(root: Path | str, design: str) -> str:
    """Return the newest scan of a store root that holds a design.

    Raises
    ------
    FileNotFoundError
        If no scan of the root holds the design.
    """
    holding = [
        scan
        for scan in scans(root)
        if (Path(root) / scan / design / MANIFEST).is_file()
    ]
    if not holding:
        raise FileNotFoundError(f"no scan of {root} holds design {design}")
    return max(holding, key=lambda scan: _last_use(Path(root) / scan))


def scans(root: Path | str) -> list[str]:
    """Return the name of every scan directory of a store root."""
    root = Path(root)
    if not root.is_dir():
        return []
    return sorted(
        entry.name for entry in root.iterdir() if entry.is_dir() and _flat(entry.name)
    )


def prune(
    root: Path | str,
    *,
    max_age: float | None = None,
    max_bytes: int | None = None,
    now: float | None = None,
) -> list[str]:
    """Remove scan directories in least-recently-used order.

    Last use includes any write to a scan or its designs, or a successful
    design lookup. Remove scans unused for longer than ``max_age`` and then
    the least recently used scans until the root contains at most
    ``max_bytes``. Scans used within the last day are retained regardless
    of limits because acquisition or reconstruction may be active. Staging
    directories older than one hour are also removed.

    Parameters
    ----------
    root : Path | str
        Design-store root.
    max_age : float, default=None
        Maximum time since last use, in seconds.
    max_bytes : int, default=None
        Maximum total size of scan directories, in bytes.
    now : float, default=None
        Reference time in seconds since the epoch; current time if omitted.

    Returns
    -------
    list of str
        Names of removed scan directories.

    Examples
    --------
    >>> import tempfile
    >>> from pulserver.host import DesignStore, prune
    >>> root = tempfile.TemporaryDirectory()
    >>> _ = DesignStore(root.name, "scan")
    >>> prune(root.name, max_age=0.0)
    []
    >>> prune(root.name, max_age=0.0, now=2e9)
    ['scan']
    >>> root.cleanup()
    """
    root = Path(root)
    now = time.time() if now is None else now
    for stage in root.glob("*/.stage-*"):
        if now - stage.stat().st_mtime > _STALE_STAGE:
            shutil.rmtree(stage, ignore_errors=True)
    used = sorted((_last_use(root / scan), scan) for scan in scans(root))
    sizes = {scan: _size(root / scan) for _, scan in used}
    removed = []
    total = sum(sizes.values())
    for last, scan in used:
        too_old = max_age is not None and now - last > max_age
        too_big = max_bytes is not None and total > max_bytes
        if now - last < _IN_USE or not (too_old or too_big):
            continue
        shutil.rmtree(root / scan, ignore_errors=True)
        total -= sizes[scan]
        removed.append(scan)
    return removed


def _last_use(directory: Path) -> float:
    """Return when anything in a scan directory, or in a design of it, was last written."""
    times = [directory.stat().st_mtime]
    for entry in directory.iterdir():
        times.append(entry.lstat().st_mtime)
        if entry.is_dir() and not entry.is_symlink():
            times.extend(path.lstat().st_mtime for path in entry.iterdir())
    return max(times)


def _read_bundle(bundle: bytes) -> tuple[dict[str, bytes], dict[str, str]]:
    """Return a bundle's files and links, by name; refuse anything else a tar can hold."""
    if len(bundle) > BUNDLE_LIMIT:
        raise ValueError(f"the bundle exceeds {BUNDLE_LIMIT} bytes")
    files: dict[str, bytes] = {}
    links: dict[str, str] = {}
    total = 0
    try:
        with tarfile.open(fileobj=io.BytesIO(bundle), mode="r:*") as archive:
            for member in archive:
                name = member.name
                if not _flat(name) or name in files or name in links:
                    raise ValueError(f"the bundle holds an entry named {name!r}")
                if member.issym():
                    if not _flat(member.linkname):
                        raise ValueError(f"{name} links outside its bundle")
                    links[name] = member.linkname
                    continue
                if not member.isfile():
                    raise ValueError(f"{name} is neither a file nor a link")
                total += member.size
                if total > BUNDLE_LIMIT:
                    raise ValueError(f"the bundle exceeds {BUNDLE_LIMIT} bytes")
                files[name] = archive.extractfile(member).read()
    except (tarfile.TarError, EOFError, OSError) as error:
        raise ValueError(f"the bundle cannot be read: {error}") from None
    return files, links


def _flat(name: str) -> bool:
    return (
        bool(name) and "/" not in name and "\\" not in name and not name.startswith(".")
    )


def _size(directory: Path) -> int:
    return sum(
        path.stat().st_size
        for path in directory.rglob("*")
        if path.is_file() and not path.is_symlink()
    )

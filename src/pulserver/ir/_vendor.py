"""Reader of the vendor file: the grouping and number formats a sequencer reads a cache in."""

from __future__ import annotations

from dataclasses import fields
from pathlib import Path

from ._convert import Format, Grouping, Quantity, VendorProfile

_FLAGS = {"true": True, "false": False}


def read_vendor(path: Path | str) -> tuple[VendorProfile, Grouping]:
    """Read a vendor profile and virtual-segment grouping specification.

    The vendor file contains ``[Grouping]`` and ``[VendorProfile]`` blocks,
    closed by their corresponding ``[... End]`` lines. Each field must
    appear as one ``name: value`` line; blank and comment lines beginning
    with ``#`` are ignored. Grouping fields are numeric or Boolean
    (``true``/``false``). A profile field is a ``Format`` name followed by
    its integer step in SI units (0 for a floating-point quantity).

    Parameters
    ----------
    path : Path | str
        Vendor file.

    Returns
    -------
    tuple of (pulserver.ir.VendorProfile, pulserver.ir.Grouping)

    Raises
    ------
    ValueError
        If a field is invalid, missing, or duplicated; no defaults apply.

    Notes
    -----
    File layout::

        [Grouping]
        boundary_gradient_hz_per_m: 100
        split_by_pulses: true
        split_by_readouts: true
        split_navigators: true
        split_edge_delays: true
        [Grouping End]
        [VendorProfile]
        grad_sample: int16 1.5e-4
        grad_amplitude: float32 0
        rf_sample: int16 3.0e-5
        rf_amplitude: float32 0
        rf_phase: float32 0
        rf_frequency: float32 0
        [VendorProfile End]

    Examples
    --------
    >>> import tempfile
    >>> from pathlib import Path
    >>> from pulserver import ir
    >>> text = '''[Grouping]
    ... boundary_gradient_hz_per_m: 100
    ... split_by_pulses: true
    ... split_by_readouts: true
    ... split_navigators: true
    ... split_edge_delays: true
    ... [Grouping End]
    ... [VendorProfile]
    ... grad_sample: int16 1.5e-4
    ... grad_amplitude: float32 0
    ... rf_sample: int16 3.0e-5
    ... rf_amplitude: float32 0
    ... rf_phase: float32 0
    ... rf_frequency: float32 0
    ... [VendorProfile End]
    ... '''
    >>> with tempfile.TemporaryDirectory() as directory:
    ...     path = Path(directory) / "vendor.txt"
    ...     _ = path.write_text(text)
    ...     profile, grouping = ir.read_vendor(path)
    >>> profile.grad_sample.format.name, profile.grad_sample.step
    ('INT16', 0.00015)
    >>> grouping.split_edge_delays
    True
    """
    blocks: dict[str, dict[str, str]] = {}
    current: dict[str, str] | None = None
    for number, raw in enumerate(Path(path).read_text().splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if current is None and line in ("[Grouping]", "[VendorProfile]"):
            name = line[1:-1]
            if name in blocks:
                raise ValueError(f"{path}:{number}: a second {line} block")
            current = blocks[name] = {}
        elif current is not None and line in ("[Grouping End]", "[VendorProfile End]"):
            current = None
        elif current is not None and ":" in line:
            key, _, value = line.partition(":")
            key = key.strip()
            if key in current:
                raise ValueError(f"{path}:{number}: {key} stated twice")
            current[key] = value.strip()
        else:
            raise ValueError(f"{path}:{number}: not part of a vendor file: {line!r}")
    if current is not None or set(blocks) != {"Grouping", "VendorProfile"}:
        raise ValueError(
            f"{path}: a vendor file is one closed [Grouping] and one closed "
            "[VendorProfile] block"
        )
    return (
        VendorProfile(**_fields(VendorProfile, blocks["VendorProfile"], _quantity)),
        Grouping(**_fields(Grouping, blocks["Grouping"], _grouping_value)),
    )


def _fields(kind: type, given: dict[str, str], parse) -> dict:
    names = [f.name for f in fields(kind)]
    if set(given) != set(names):
        missing = sorted(set(names) - set(given))
        unknown = sorted(set(given) - set(names))
        raise ValueError(
            f"[{kind.__name__}] is missing {missing} and states unknown {unknown}"
        )
    values = {}
    for name in names:
        try:
            values[name] = parse(name, given[name])
        except (KeyError, ValueError):
            raise ValueError(
                f"[{kind.__name__}] {name}: cannot read {given[name]!r}"
            ) from None
    return values


def _grouping_value(name: str, text: str) -> float | bool:
    if name == "boundary_gradient_hz_per_m":
        return float(text)
    return _FLAGS[text.lower()]


def _quantity(_: str, text: str) -> Quantity:
    format_name, step = text.split()
    return Quantity(Format[format_name.upper()], float(step))

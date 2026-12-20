"""Scanner protocol parameters and their text form on the interpreter wire."""

from ._keys import (
    ConfigKey,
    Excitation,
    ImagingMode,
    PreparationType,
    SequenceType,
    TriggerType,
    UIParam,
    UserKey,
)
from ._prescription import ORIENTATIONS as _ORIENTATIONS
from ._schema import InputMode, Kind, Parameter, TEPreset, TRPreset
from ._wire import (
    Display,
    Validation,
    format_listing,
    format_validation,
    format_values,
    parse_listing,
    parse_validation,
    parse_values,
)

#: Named rotations from logical readout, phase and slice axes to physical
#: x, y and z gradient axes (physical = R logical). Axial maps to (x, y, z),
#: coronal to (x, z, -y), and sagittal to (y, z, x).
ORIENTATIONS = _ORIENTATIONS

__all__ = [
    "ORIENTATIONS",
    "ConfigKey",
    "Display",
    "Excitation",
    "ImagingMode",
    "InputMode",
    "Kind",
    "Parameter",
    "PreparationType",
    "SequenceType",
    "TEPreset",
    "TRPreset",
    "TriggerType",
    "UIParam",
    "UserKey",
    "Validation",
    "format_listing",
    "format_validation",
    "format_values",
    "parse_listing",
    "parse_validation",
    "parse_values",
]

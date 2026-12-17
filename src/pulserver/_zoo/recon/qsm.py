"""Reconstruct multi-echo 3D gradient-echo data with fast-qsm.

Return separate series for RSS, T2* and QSM, for SWI outside phantoms, and
for DECOMPOSE in brain imaging. The individual echoes are not returned.

Coil sensitivities are estimated from the first echo and reused for all
subsequent echoes. Using the same sensitivity maps preserves echo-to-echo
phase evolution: estimating maps independently at each echo would absorb
part of its phase. Reuse also avoids estimating maps from low-SNR late
echoes and eliminates one NLINV calculation per subsequent echo.
"""

import logging

from pulserver.recon.handlers import pics as _pics
from pulserver.recon.handlers import pics_wave as _pics_wave
from pulserver.recon.handlers.qsm import PLUGIN  # noqa: F401

_log = logging.getLogger("pulserver.recon")
_estimated_maps = _pics.coil_maps


def _first_echo_maps(context, data, *, estimate, required=True):
    """Return the maps the slice's first echo stored for a later echo; estimate them otherwise."""
    import torch

    buffer = data.data
    location = int(data.counters.get("slice", 0))
    polarity = int(data.counters.get("set", 0))
    own = (location, polarity) if polarity else location
    echo = int(buffer.reference.idx.contrast) if buffer is not None else 0
    if echo > 0 and own in context.coil_maps:
        _log.info(
            "echo %d of slice %d takes the coil sensitivities of the first echo",
            echo,
            location,
        )
        return torch.tensor(context.coil_maps[own].maps)
    return _estimated_maps(context, data, estimate=estimate, required=required)


_pics.coil_maps = _first_echo_maps


# The wave-CAIPI solve fits its maps by calling nlinv_estimate on each echo's
# wave-free calibration readouts directly; the first echo's are kept in the
# stream's memos (ReconContext takes no new attributes) and given to the later
# echoes.
import threading  # noqa: E402

from pulserver.recon.handlers.qsm import QsmRecon  # noqa: E402

_unit = threading.local()
#: Key of the first echo's wave-CAIPI maps in :attr:`ReconContext.memos`.
_WAVE_MAPS = "qsm first-echo wave-CAIPI maps"
_wave_image = QsmRecon.wave_image
_nlinv_estimate = _pics_wave.nlinv_estimate


def _first_echo_wave_image(self, context, data):
    _unit.current = (context, int(data.data.reference.idx.contrast))
    try:
        return _wave_image(self, context, data)
    finally:
        _unit.current = None


def _first_echo_nlinv(kspace, traj=None, shape=None):
    current = getattr(_unit, "current", None)
    if current is None:
        return _nlinv_estimate(kspace, traj, shape)
    context, echo = current
    kept = context.memos.get(_WAVE_MAPS)
    if (
        echo > 0
        and kept is not None
        and tuple(kept.shape[1:]) == tuple(kspace.shape[1:])
    ):
        _log.info(
            "echo %d takes the wave-CAIPI coil sensitivities of the first echo", echo
        )
        return kept.clone()
    maps = _nlinv_estimate(kspace, traj, shape)
    if echo == 0:
        context.memos[_WAVE_MAPS] = maps
    return maps


QsmRecon.wave_image = _first_echo_wave_image
_pics_wave.nlinv_estimate = _first_echo_nlinv

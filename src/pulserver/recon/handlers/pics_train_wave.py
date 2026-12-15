"""Parallel-imaging compressed-sensing reconstruction of the image the readouts of a train fill, Cartesian or wave-CAIPI."""

from __future__ import annotations

__all__ = ["PLUGIN", "PicsTrainWaveRecon"]

from .pics_train import PicsTrainRecon
from .pics_wave import WaveCaipi


class PicsTrainWaveRecon(WaveCaipi, PicsTrainRecon):
    """Images of :class:`~pulserver.recon.handlers.pics_train.PicsTrainRecon`, a wave-CAIPI volume's by :meth:`~pulserver.recon.handlers.pics_wave.WaveCaipi.wave_image`.

    Parameters
    ----------
    wavelet, iterations, kspace_filter, gradient_unwarp, intensity_correction
        As :class:`~pulserver.recon.handlers.pics_train.PicsTrainRecon`.
    """


PLUGIN = PicsTrainWaveRecon()

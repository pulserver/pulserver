"""Cartesian parallel-imaging compressed-sensing reconstruction of the image the readouts of a train fill, as ``bart nlinv`` and ``bart pics``, partial Fourier solved for a real image times its phase."""

from __future__ import annotations

__all__ = ["PLUGIN", "PicsTrainRecon"]

from ..gadgets import Prewhiten, RemoveReadoutOversampling, ZeroFillAsymmetricEcho
from .pics import PicsRecon


class PicsTrainRecon(PicsRecon):
    """Images of :class:`~pulserver.recon.handlers.pics.PicsRecon` from readouts whose ``contrast`` counter numbers their place in a train.

    Everything is :class:`~pulserver.recon.handlers.pics.PicsRecon`'s but
    ``merge`` and the gadget list, which ``__init__`` sets.

    The echoes of a fast spin echo train and the excitations of one inversion
    shot are labelled ``ECO`` by their place in the train, and fill different
    phase encodes of one k-space. ``contrast`` is therefore neither an image
    selector nor an axis: it is merged, so a unit holds one k-space that every
    value of it fills, and closes when ``LAST_IN_SLICE`` has arrived for each.

    Two readouts of a unit that share their phase encode and partition replace
    one another, with a warning. The readouts of a train mix calibration and
    imaging lines, so the receive channels are compressed as each unit
    closes rather than as the readouts arrive. A scan whose contrasts are images, such as a
    multi-echo gradient echo, is reconstructed by
    :class:`~pulserver.recon.handlers.pics.PicsRecon`.

    Parameters
    ----------
    wavelet : float, default=0.005
        ``lambda``, relative to the data scaling ``pics`` estimates.
    iterations : int, default=30
        Iterations of the solve.
    kspace_filter, gradient_unwarp, intensity_correction : bool, default=True
        As :class:`~pulserver.recon.handlers.pics.PicsRecon`.
    """

    def __init__(
        self,
        wavelet: float = 0.005,
        iterations: int = 30,
        *,
        kspace_filter: bool = True,
        gradient_unwarp: bool = True,
        intensity_correction: bool = True,
    ) -> None:
        super().__init__(
            wavelet,
            iterations,
            kspace_filter=kspace_filter,
            gradient_unwarp=gradient_unwarp,
            intensity_correction=intensity_correction,
        )
        self.merge = ("contrast",)
        self.gadgets = (
            Prewhiten(),
            ZeroFillAsymmetricEcho(),
            RemoveReadoutOversampling(),
        )


PLUGIN = PicsTrainRecon()

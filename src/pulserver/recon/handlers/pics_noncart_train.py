"""``pics_noncart`` of readouts that number their place in a train of excitations, the train taken as one image."""

from __future__ import annotations

__all__ = ["PLUGIN", "PicsNoncartTrainRecon"]

from .pics_noncart import PicsNoncartRecon


class PicsNoncartTrainRecon(PicsNoncartRecon):
    """:class:`PicsNoncartRecon` of the readouts of every place in a train of excitations as one image.

    Everything is :class:`PicsNoncartRecon`'s but ``merge``, which
    ``__init__`` sets.

    A sequence that plays a train of excitations after one preparation, an
    inversion, and numbers each readout by its place in the train
    (``contrast``, ``ECO``) would be reconstructed as one image per place,
    each from a single view per partition. Here the place is a merged counter
    (:class:`~pulserver.recon.ReconPlugin`): readouts are placed by their other
    counters, which differ between places, and a unit closes once its closing
    flag has arrived at every place.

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


PLUGIN = PicsNoncartTrainRecon()

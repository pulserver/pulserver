"""Releasing a reconstruction buffer retains its geometry."""

import numpy as np
import pytest

from pulserver import mrd, recon


@pytest.mark.parametrize("compact", [False, True])
@pytest.mark.parametrize("compressed", [False, True])
def test_release_retains_extents(compact, compressed):
    space = mrd.EncodingSpace(
        index=0,
        coils=2,
        readout=8,
        phase_encodes=4,
        partitions=1,
        loops=(),
        loop_sizes=(),
        recon_matrix=(4, 8),
    )
    buffer = recon.ReconBuffer(space, compact=compact)
    if compressed:
        buffer.kspace = np.zeros((1, 4, 8), dtype=np.complex64)
    expected = {"coil": 1 if compressed else 2, "phase_encode": 4, "readout": 8}
    assert buffer.extents == expected
    for _ in range(2):
        buffer.release()
        assert buffer.kspace.shape == (0,)
        assert buffer.trajectory is None
        assert buffer.extents == expected

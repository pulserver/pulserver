"""Prescriptions used for IR geometry and design-service tests."""

import numpy as np
from scipy.spatial.transform import Rotation

#: A field-of-view offset along the logical axes, in metres.
OFFSET = np.array([0.02, -0.012, 0.0])
#: A prescription turned 20 degrees in plane about z, then tilted 30 degrees about x.
OBLIQUE = Rotation.from_euler("zx", [20.0, 30.0], degrees=True).as_matrix()
#: The oblique prescription with its phase-encoding axis reversed: a reflection.
REFLECTED = OBLIQUE @ np.diag([1.0, -1.0, 1.0])
#: The prescriptions a scan is repeated under, with their test ids.
ORIENTATIONS = {"axial": np.eye(3), "oblique": OBLIQUE, "reflected": REFLECTED}

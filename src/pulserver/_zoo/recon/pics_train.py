"""Apply ``pics`` to acquisitions in which an echo train samples one image.

Merge the echo counter (``ECO``) within each reconstruction unit, returning
one image per slice and loop position.
"""

from pulserver.recon.handlers.pics_train import PLUGIN  # noqa: F401

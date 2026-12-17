"""Apply ``pics_noncart`` to acquisitions in which an echo train samples one image.

Merge the echo counter (``ECO``) within each reconstruction unit, returning
one image per slice and loop position.
"""

from pulserver.recon.handlers.pics_noncart_train import PLUGIN  # noqa: F401

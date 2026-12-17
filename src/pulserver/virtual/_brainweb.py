"""BrainWeb's normal brain, sampled as the virtual scanner's tissue."""

from __future__ import annotations

import functools
import math
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING

import numpy as np
import pypulseqpp as pp
from blochsim.simulators.gradient_echo import FAT_SPECTRA

from ._coils import Coil

if TYPE_CHECKING:
    from ._tissue import Tissue
from ._phantom import Phantom

#: The tissue classes of BrainWeb's normal brain, in the order of the fuzzy
#: model brainweb-dl returns for its subject 0, each with the T1, T2 and T2*,
#: in s, and the proton density BrainWeb's MRI simulator gives it at 1.5 T, as
#: its tissue MR parameters list them
#: (https://brainweb.bic.mni.mcgill.ca/brainweb/tissue_mr_parameters.txt).
TISSUES = {
    "background": (0.0, 0.0, 0.0, 0.0),
    "CSF": (2.569, 0.329, 0.058, 1.0),
    "grey matter": (0.833, 0.083, 0.069, 0.86),
    "white matter": (0.5, 0.07, 0.061, 0.77),
    "fat": (0.35, 0.07, 0.058, 1.0),
    "muscle and skin": (0.9, 0.047, 0.030, 1.0),
    "skin": (2.569, 0.329, 0.058, 1.0),
    "skull": (0.0, 0.0, 0.0, 0.0),
    "glial matter": (0.833, 0.083, 0.069, 0.86),
    "connective tissue": (0.5, 0.07, 0.061, 0.77),
}

#: The field, in T, at which BrainWeb's simulator gives :data:`TISSUES`.
TISSUES_FIELD_T = 1.5

#: T1 of the brain's tissue classes as Rooney et al. fit it in vivo from 0.2 T
#: to 7 T (Magn Reson Med 57:308, 2007), ``T1 = a * B0**b`` with T1 in s and
#: B0 in T, as ``(a, b)``: white matter's for white matter and connective
#: tissue, internal grey matter's for grey and glial matter.
T1_FITS = {
    "white matter": (0.583, 0.382),
    "connective tissue": (0.583, 0.382),
    "grey matter": (0.857, 0.376),
    "glial matter": (0.857, 0.376),
}

#: T1, in s, of ventricular CSF, which Rooney et al. found the same at every
#: field from 0.2 T to 7 T. BrainWeb gives skin CSF's relaxation, so skin
#: takes it too.
CSF_T1 = 4.3

#: Exponents ``b`` of the power laws ``T1 ~ B0**b`` that Bottomley et al. fit
#: to skeletal muscle and adipose tissue from 1 MHz to 100 MHz (Med Phys
#: 11:425, 1984), applied to BrainWeb's T1 at 1.5 T.
T1_EXPONENTS = {
    "muscle and skin": 0.4203,
    "fat": 0.1743,
}

#: Fields, in T, at which Cox and Gowland measured brain T2 in vivo with
#: gradient-echo sampling of a spin echo (Magn Reson Med 64:1440, 2010), and
#: the T2, in s, of frontal grey matter and of white matter at each: T2 falls
#: linearly with field between them. Grey matter's is taken for glial matter,
#: white matter's for connective tissue.
T2_FIELDS_T = (1.5, 3.0, 7.0)
T2_MEASURED = {
    "grey matter": (0.087, 0.076, 0.047),
    "glial matter": (0.087, 0.076, 0.047),
    "white matter": (0.080, 0.071, 0.047),
    "connective tissue": (0.080, 0.071, 0.047),
}

#: Fields, in T, at which Daoust et al. measured the T2 of ventricular CSF in
#: vivo (Magn Reson Imaging 44:72, 2017), and that T2, in s, at each: free
#: water's at 3 T, about half of it at 7 T, where exchange with the dissolved
#: glucose shortens it. CSF T2 falls linearly with field between them.
CSF_T2_FIELDS_T = (3.0, 7.0)
CSF_T2_MEASURED = (2.0, 0.9)

#: Fields, in T, at which Peters et al. measured brain T2* in vivo (Magn
#: Reson Imaging 25:748, 2007), and the T2*, in s, of cortical grey matter and
#: of white matter at each: T2* falls linearly with field between them. Grey
#: matter's is taken for glial matter, white matter's for connective tissue.
T2_STAR_FIELDS_T = (1.5, 3.0, 7.0)
T2_STAR_MEASURED = {
    "grey matter": (0.0840, 0.0660, 0.0332),
    "glial matter": (0.0840, 0.0660, 0.0332),
    "white matter": (0.0662, 0.0532, 0.0268),
    "connective tissue": (0.0662, 0.0532, 0.0268),
}

#: Volume magnetic susceptibility, in ppm (SI), of air, and of water, which
#: every tissue class of the head is taken to have (Schenck, Med Phys 23:815,
#: 1996).
AIR_PPM, WATER_PPM = 0.36, -9.05

#: MNI coordinates, in mm, of the first voxel of the model, whose 1 mm voxels
#: run along z, y and x, x fastest.
_FIRST_VOXEL_MM = {"x": -90.0, "y": -126.0, "z": -72.0}


class BrainWeb:
    """BrainWeb normal-brain phantom with one or more receive coils.

    The BrainWeb fuzzy model specifies tissue volume fractions in 1 mm
    isotropic voxels. Head-first supine placement aligns the MNI origin
    (anterior commissure) with scanner isocentre, with physical x, y and z
    pointing to the subject's left, posterior and superior, respectively.
    The receive sensitivities are defined as in
    :class:`~pulserver.virtual.Phantom` and remain fixed in the physical frame
    during :class:`~pulserver.virtual.RigidMotion`.

    Parameters
    ----------
    coils : int, default=1
        Receive channels.
    period : float, default=0.5
        Spatial period of the sensitivities, in metres.
    depth : float, default=0.5
        Modulation depth of the coil sensitivities.
    directory : Path | str, default=None
        brainweb-dl cache directory; defaults to ``BRAINWEB_DIR`` if set,
        otherwise ``~/.cache/brainweb``.
    susceptibility : bool, default=True
        Include susceptibility-induced off-resonance.
    t2_prime : Mapping[str, float], default=None
        T2' overrides by tissue class (s), independent of field strength;
        replace values calculated by :meth:`relaxation`.
    diffusion : Mapping[str, float], default=None
        Isotropic diffusion coefficients by tissue class (m²/s); see the preset
        :attr:`DIFFUSION`. Unspecified classes have zero diffusion.
    fat_peaks : Sequence[tuple[float, float]], default=None
        Fat spectrum as ``(shift_ppm, fraction)`` pairs relative to water;
        see :attr:`FAT_PEAKS`. None: single pypulseqpp fat resonance.

    Raises
    ------
    ValueError
        If ``t2_prime`` or ``diffusion`` specifies an unknown tissue class,
        or the sum of the ``fat_peaks`` fractions is not positive.

    Notes
    -----
    - The tissue model is Collins et al., IEEE Trans Med Imaging 17:463, 1998;
      brainweb-dl downloads it on first use into its cache.
    - :meth:`relaxation` determines T1, T2 and T2' at the specified field
      strength using in vivo measurements at multiple field strengths where
      available. Other values and proton densities are obtained from
      BrainWeb's MR simulator at 1.5 T
      (Kwan et al., IEEE Trans Med Imaging 18:1085, 1999).
    - Fat precesses at pypulseqpp's fat chemical shift or at the spectral
      peaks specified by ``fat_peaks``. When susceptibility is enabled,
      :attr:`field_ppm` provides additional voxel-dependent off-resonance.
      For a multi-peak spectrum, each peak contributes a separate entry;
      proton density is apportioned by the fractions normalized to sum to one.

    Examples
    --------
    The model is downloaded on first use of :attr:`fractions`, not on
    construction:

    >>> from pulserver.virtual import BrainWeb
    >>> brain = BrainWeb(coils=2)
    >>> brain.coils, brain.susceptibility
    (2, True)
    """

    #: The six-peak spectrum of fat, ``(shift_ppm, fraction)`` relative to
    #: water: blochsim's ``middleton2009`` entry of
    #: ``blochsim.simulators.gradient_echo.FAT_SPECTRA``, the methyl,
    #: methylene, allylic, diallylic, glycerol and olefinic resonances. The
    #: olefinic peak lies on the water side, out of reach of a fat-saturation
    #: pulse centred on the methylene peak.
    FAT_PEAKS = FAT_SPECTRA["middleton2009"]

    #: Isotropic diffusion coefficients, in m²/s, of the tissue classes whose
    #: water diffusion is measured: the apparent diffusion coefficients of
    #: cortical grey matter and of white matter in adults (Helenius et al.,
    #: AJNR Am J Neuroradiol 23:194, 2002), which glial matter and connective
    #: tissue take as BrainWeb gives them those tissues' relaxation, and that
    #: of free water at 37 degrees C for CSF (Holz et al., Phys Chem Chem Phys
    #: 2:4740, 2000).
    DIFFUSION = MappingProxyType(
        {
            "CSF": 3.0e-9,
            "grey matter": 0.89e-9,
            "white matter": 0.70e-9,
            "glial matter": 0.89e-9,
            "connective tissue": 0.70e-9,
        }
    )

    def __init__(
        self,
        *,
        coils: int = 1,
        period: float = 0.5,
        depth: float = 0.5,
        directory: Path | str | None = None,
        susceptibility: bool = True,
        t2_prime: Mapping[str, float] | None = None,
        diffusion: Mapping[str, float] | None = None,
        fat_peaks: Sequence[tuple[float, float]] | None = None,
    ) -> None:
        for given in (t2_prime, diffusion):
            unknown = set(given or ()) - set(TISSUES)
            if unknown:
                raise ValueError(f"BrainWeb has no tissue class {sorted(unknown)}")
        self._coils = Phantom((), coils=coils, period=period, depth=depth)
        self.coils = coils
        self.directory = directory
        self.susceptibility = susceptibility
        self.t2_prime = dict(t2_prime or {})
        self.diffusion = dict(diffusion or {})
        self.fat_peaks = None
        if fat_peaks is not None:
            total = sum(fraction for _, fraction in fat_peaks)
            if not total > 0.0:
                raise ValueError("fat needs at least one peak of positive fraction")
            self.fat_peaks = tuple(
                (ppm, fraction / total) for ppm, fraction in fat_peaks
            )

    @functools.cached_property
    def fractions(self) -> np.ndarray:
        """Tissue volume fractions, ``(z, y, x, tissue)``, downloaded on first access.

        Raises
        ------
        ValueError
            If the model does not contain one fraction per tissue class.
        """
        import brainweb_dl

        # C order, as every sampling of the model reshapes it: brainweb-dl
        # returns the NIfTI file's Fortran order.
        fractions = np.ascontiguousarray(
            brainweb_dl.get_mri(0, "fuzzy", brainweb_dir=self.directory),
            dtype=np.float32,
        )
        if fractions.ndim != 4 or fractions.shape[3] != len(TISSUES):
            raise ValueError(
                f"BrainWeb's fuzzy model holds {len(TISSUES)} tissues per voxel, "
                f"not the shape {fractions.shape}"
            )
        return fractions

    @functools.cached_property
    def field_ppm(self) -> np.ndarray:
        """Susceptibility-induced B0 field after first-order shimming, ``(z, y, x)``, in ppm of B0.

        The model assigns water susceptibility to tissue, and air
        susceptibility to the background fraction of voxels with a majority
        background fraction and their immediate neighbours. Isolated
        background fractions within the scalp and skull are treated as tissue.
        The susceptibility distribution is convolved with the dipole kernel
        along the physical z axis (B0), including the Lorentz-sphere term
        (Marques and Bowtell, Concepts Magn Reson B 25:65, 2005).
        To account for the field discontinuity at the air-tissue interface,
        the field in interface and adjacent tissue voxels is estimated from
        interior tissue voxels. Constant and linear field terms fitted to
        voxels containing at least 50 % tissue are removed.
        """
        return _susceptibility_field(self.fractions[..., 0])

    def relaxation(self, field_t: float) -> dict[str, tuple[float, float, float]]:
        """Return the T1, T2 and T2', in s, of each tissue class at ``field_t`` T.

        Field-dependent in vivo measurements are used where available;
        other values are derived from BrainWeb's parameters at 1.5 T.
        ``t2_prime`` overrides T2' by tissue class. T2' is infinite for
        classes without valid T2 and T2* parameters.

        Parameters
        ----------
        field_t : float
            Field, in T.

        Returns
        -------
        dict[str, tuple[float, ...]]
            ``(T1, T2, T2')`` in s, by tissue class.

        Raises
        ------
        ValueError
            If ``field_t`` is not above zero.

        Notes
        -----
        - T1 for white matter, grey matter, glial matter and connective
          tissue follows the fit of Rooney et al. (``T1_FITS``).
          CSF and skin use the field-independent value ``CSF_T1``.
          For muscle and fat, BrainWeb's value at 1.5 T is scaled by
          ``(field_t / 1.5)**b`` (``T1_EXPONENTS``).
        - T2 for brain tissues follows the measurements of Cox and Gowland
          (``T2_MEASURED``) and for CSF, those of Daoust et al.
          (``CSF_T2_MEASURED``). Values are linearly interpolated in field
          strength and clamped to the nearest measured endpoint outside
          the measured range. Other classes use BrainWeb's values.
        - For brain tissue classes, T2' is computed as
          ``1 / (1/T2* - 1/T2)``, with T2* interpolated and clamped as
          for T2 using Peters et al.'s measurements (``T2_STAR_MEASURED``).
          The CSF model has no mesoscopic field inhomogeneity and uses
          infinite T2'. For other classes, T2' derived from the BrainWeb
          values at 1.5 T is scaled by ``1.5 / field_t``, corresponding
          to R2' proportional to field strength in the static-dephasing
          regime (Yablonskiy and Haacke, Magn Reson Med 32:749, 1994).

        Examples
        --------
        >>> from pulserver.virtual import BrainWeb
        >>> t1, t2, _ = BrainWeb().relaxation(3.0)["white matter"]
        >>> round(t1, 2), round(t2, 3)
        (0.89, 0.071)
        """
        if not field_t > 0.0:
            raise ValueError(f"tissues relax at a field above zero, not {field_t} T")
        ratio = field_t / TISSUES_FIELD_T
        relaxed = {}
        for name, (t1, t2, t2_star, _) in TISSUES.items():
            t2_prime = self.t2_prime.get(name, _t2_prime(t2, t2_star) / ratio)
            if name in T1_FITS:
                a, b = T1_FITS[name]
                t1 = a * field_t**b
            elif name in ("CSF", "skin"):
                t1 = CSF_T1
            else:
                t1 *= ratio ** T1_EXPONENTS.get(name, 0.0)
            if name in T2_MEASURED:
                t2 = float(np.interp(field_t, T2_FIELDS_T, T2_MEASURED[name]))
            elif name == "CSF":
                t2 = float(np.interp(field_t, CSF_T2_FIELDS_T, CSF_T2_MEASURED))
            if name in self.t2_prime:
                pass
            elif name in T2_STAR_MEASURED:
                t2_star = float(
                    np.interp(field_t, T2_STAR_FIELDS_T, T2_STAR_MEASURED[name])
                )
                t2_prime = _t2_prime(t2, t2_star)
            elif name == "CSF":
                t2_prime = math.inf
            relaxed[name] = (t1, t2, t2_prime)
        return relaxed

    def proton_density(
        self, points: np.ndarray, *, normal: np.ndarray, thickness: float
    ) -> np.ndarray:
        """Return slab-averaged proton density at ``(n, 3)`` physical positions in metres.

        At each sample, tissue proton densities are weighted by their volume
        fractions in the nearest voxel. Samples at approximately 1 mm
        intervals along the slab normal are averaged across the thickness.
        Samples outside the model contribute zero.

        Parameters
        ----------
        points : np.ndarray
            ``(n, 3)`` physical points, in m.
        normal : np.ndarray
            ``(3,)`` slab normal.
        thickness : float
            Slab thickness, in m.

        Returns
        -------
        np.ndarray
            ``(n,)`` density.

        Examples
        --------
        The model is downloaded on first use:

        >>> import numpy as np
        >>> from pulserver.virtual import BrainWeb
        >>> points = np.zeros((1, 3))
        >>> BrainWeb().proton_density(points, normal=np.array([0.0, 0.0, 1.0]), thickness=5e-3)  # doctest: +SKIP
        """
        return _slab_density(
            self.fractions, np.asarray(points, dtype=float), normal, thickness
        )

    def tissue(
        self,
        spacing: float = 1e-3,
        *,
        field_t: float | None = None,
        off_resonance_hz: float = 0.0,
        region: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
        coil: Coil | None = None,
    ) -> Tissue:
        """Return brain tissue sampled on cubes of width ``spacing`` for the Fourier engine.

        Integer-millimetre spacing averages the original 1 mm voxels in cubes.
        A spacing of 1 mm divided by an integer (0.5 mm, 1/3 mm, ...)
        subdivides each original voxel into cubes with unchanged tissue
        fractions. When susceptibility is enabled, :attr:`field_ppm` is
        linearly interpolated at the cube centres (:func:`bartorch.interpolate`).
        This avoids periodic intensity modulation along the phase-encoding
        axis of distorted EPI due to artificial millimetre-scale field steps.

        Raises
        ------
        ValueError
            If ``spacing`` is not an integer multiple or reciprocal-integer
            fraction of 1 mm, ``field_t`` is unspecified, or a separate
            ``coil`` is supplied for a phantom with multiple receive channels.

        Parameters
        ----------
        spacing : float, default=1e-3
            Cube width, in m.
        field_t : float, default=None
            Field, in T; required.
        off_resonance_hz : float, default=0.0
            Frequency offset added to every entry, in Hz.
        region : Callable[[np.ndarray, np.ndarray], np.ndarray], default=None
            ``region(positions, frequency_hz)`` returning an ``(n,)`` boolean
            mask of the entries to keep.
        coil : Coil, default=None
            RF transmit/receive coil model.

        Returns
        -------
        ``Tissue``
            One entry per tissue with nonzero proton density and volume fraction
            in each cube (one per spectral peak for multi-peak fat).

        Examples
        --------
        The model is downloaded on first use:

        >>> from pulserver.virtual import BrainWeb
        >>> tissue = BrainWeb().tissue(4e-3, field_t=3.0)  # doctest: +SKIP
        """
        from ._tissue import Tissue, transmitted

        split = _split(spacing)
        if coil is not None and self.coils > 1:
            raise ValueError(
                "a phantom received by coils of its own is not scanned with a coil"
            )
        if split > 1:
            sampled = self._split(split, field_t, off_resonance_hz, region)
        else:
            sampled = self._sampled(spacing, field_t, off_resonance_hz, region)
        positions, density, t1, t2, frequency, t2_prime, diffusion = sampled
        return Tissue(
            positions=positions,
            density=density,
            t1=t1,
            t2=t2,
            t2_prime=t2_prime,
            frequency=frequency,
            spacing=spacing,
            axes=np.eye(3),
            transmit=None if coil is None else transmitted(coil, positions),
            receive=self._coils._received if coil is None else coil.receive,
            coils=self.coils if coil is None else coil.receive_channels,
            diffusion=diffusion if np.any(diffusion) else None,
        )

    def _sampled(
        self,
        spacing: float,
        field_t: float | None,
        off_resonance_hz: float,
        region: Callable[[np.ndarray, np.ndarray], np.ndarray] | None,
    ) -> tuple[np.ndarray, ...]:
        """Return the centres, proton densities, T1, T2, frequencies, T2' and diffusion coefficients of the tissues of the cubes ``spacing`` wide."""
        from pypulseqpp.sequences import FAT_SHIFT_PPM

        if field_t is None:
            raise ValueError(
                "BrainWeb's fat has a chemical shift: scan it at a field_t"
            )
        step = round(spacing / 1e-3)
        cubes = _cubes(self.fractions, step)
        field = np.zeros(cubes.shape[:3], dtype=np.float32)
        if self.susceptibility:
            field = _cubes(self.field_ppm[..., None], step)[..., 0]
        per_ppm = 1e-6 * pp.Opts().gamma * field_t
        fat = self.fat_peaks or ((FAT_SHIFT_PPM, 1.0),)
        spectra = [
            [(per_ppm * ppm, weight) for ppm, weight in fat]
            if name == "fat"
            else [(0.0, 1.0)]
            for name in TISSUES
        ]
        fractions = cubes.reshape(-1, len(TISSUES))
        inhomogeneity = per_ppm * field.reshape(-1)
        index = np.indices(cubes.shape[:3]).reshape(3, -1).T
        voxel = step * index + 0.5 * (step - 1)
        z, y, x = (
            voxel[:, axis] + _FIRST_VOXEL_MM[name] for axis, name in enumerate("zyx")
        )
        positions = 1e-3 * np.column_stack([-x, -y, z])
        relaxed = self.relaxation(field_t)
        points, rows = [], []
        for tissue, (name, (*_, density)) in enumerate(TISSUES.items()):
            t1, t2, t2_prime = relaxed[name]
            fraction = fractions[:, tissue]
            kept = np.flatnonzero((fraction > 0.0) & (density > 0.0))
            for shift, weight in spectra[tissue]:
                frequency = shift + off_resonance_hz + inhomogeneity[kept]
                held = kept
                if region is not None:
                    inside = region(positions[held], frequency)
                    held, frequency = held[inside], frequency[inside]
                points.append(positions[held])
                rows.append(
                    np.column_stack(
                        [
                            weight * density * fraction[held] * (step * 1e-3) ** 3,
                            np.full(held.size, t1),
                            np.full(held.size, t2),
                            frequency,
                            np.full(held.size, t2_prime),
                            np.full(held.size, self.diffusion.get(name, 0.0)),
                        ]
                    )
                )
        return (np.concatenate(points), *np.concatenate(rows).T)

    def _split(
        self,
        split: int,
        field_t: float | None,
        off_resonance_hz: float,
        region: Callable[[np.ndarray, np.ndarray], np.ndarray] | None,
    ) -> tuple[np.ndarray, ...]:
        """Return the entries of :meth:`_sampled` at 1 mm, each split into ``split``**3 cubes at the field interpolated at their centres."""
        import bartorch
        import torch

        positions, density, t1, t2, frequency, t2_prime, diffusion = self._sampled(
            1e-3, field_t, off_resonance_hz, None
        )
        step = (np.arange(split) + 0.5) / split - 0.5
        offsets = np.stack(np.meshgrid(step, step, step, indexing="ij"), -1).reshape(
            -1, 3
        )
        count = len(offsets)
        positions = (positions[:, None, :] + 1e-3 * offsets[None]).reshape(-1, 3)
        frequency = np.repeat(frequency, count)
        if self.susceptibility:
            field = np.asarray(self.field_ppm, dtype=np.float32)
            voxel = np.column_stack(
                [
                    1e3 * positions[:, 2] - _FIRST_VOXEL_MM["z"],
                    -1e3 * positions[:, 1] - _FIRST_VOXEL_MM["y"],
                    -1e3 * positions[:, 0] - _FIRST_VOXEL_MM["x"],
                ]
            )
            centre = np.repeat(np.round(voxel.reshape(-1, count, 3).mean(1)), count, 0)
            # past the outermost voxel centres the field is held at theirs
            at = np.clip(voxel, 0.0, np.array(field.shape) - 1.0)
            sampled = (
                bartorch.interpolate(
                    torch.from_numpy(field),
                    torch.from_numpy(at.astype(np.float32)).reshape(-1, 1, 1, 3),
                    axes=(0, 1, 2),
                )
                .real.numpy()
                .reshape(-1)
            )
            own = field[tuple(centre.astype(np.int64).T)]
            frequency = frequency + 1e-6 * pp.Opts().gamma * field_t * (sampled - own)
        density = np.repeat(density, count) / count
        t1, t2, t2_prime, diffusion = (
            np.repeat(v, count) for v in (t1, t2, t2_prime, diffusion)
        )
        if region is not None:
            inside = region(positions, frequency)
            positions, density, t1, t2, frequency, t2_prime, diffusion = (
                v[inside]
                for v in (positions, density, t1, t2, frequency, t2_prime, diffusion)
            )
        return positions, density, t1, t2, frequency, t2_prime, diffusion


def _t2_prime(t2: float, t2_star: float) -> float:
    """Return the T2' that T2 and T2*, in s, leave, R2' = R2* - R2; infinite for a tissue without either."""
    if not 0.0 < t2_star < t2:
        return math.inf
    return 1.0 / (1.0 / t2_star - 1.0 / t2)


def _split(spacing: float) -> int:
    """Return how many cubes a voxel is split into along each axis at ``spacing``: 1 for a whole number of millimetres."""
    if spacing < 1e-3:
        split = round(1e-3 / spacing)
        if split >= 2 and math.isclose(1e-3 / split, spacing, rel_tol=1e-6):
            return split
        raise ValueError(
            f"BrainWeb is sampled in whole millimetres or whole fractions of one, not {spacing} m"
        )
    _whole_millimetres(spacing)
    return 1


def _whole_millimetres(spacing: float) -> None:
    step = round(spacing / 1e-3)
    if step < 1 or not math.isclose(step * 1e-3, spacing, rel_tol=1e-6):
        raise ValueError(f"BrainWeb is sampled in whole millimetres, not {spacing} m")


def _slab_density(
    fractions: np.ndarray, points: np.ndarray, normal: np.ndarray, thickness: float
) -> np.ndarray:
    """Return the proton density at ``(n, 3)`` physical points, averaged over 1 mm steps across the slab."""
    densities = np.array([density for *_, density in TISSUES.values()])
    first = np.array([_FIRST_VOXEL_MM[axis] for axis in "xyz"])
    size = np.array(fractions.shape[2::-1])
    steps = max(1, round(thickness / 1e-3))
    total = np.zeros(len(points))
    for offset in (np.arange(steps) - 0.5 * (steps - 1)) * thickness / steps:
        shifted = points + offset * np.asarray(normal, dtype=float)
        mni = 1e3 * shifted * np.array([-1.0, -1.0, 1.0])
        voxel = np.rint(mni - first).astype(int)
        inside = np.all((voxel >= 0) & (voxel < size), axis=1)
        x, y, z = voxel[inside].T
        total[inside] += fractions[z, y, x] @ densities
    return total / steps


def _susceptibility_field(background: np.ndarray) -> np.ndarray:
    """Return the shimmed field, in ppm, of a head whose voxels ``(z, y, x)`` the background fills the fraction ``background`` of."""
    from scipy import fft

    air = _air(background)
    contrast = ((1.0 - air) * (WATER_PPM - AIR_PPM)).astype(np.float32)
    shape = [fft.next_fast_len(3 * size // 2, real=True) for size in contrast.shape]
    kz = np.fft.fftfreq(shape[0]).astype(np.float32)[:, None, None]
    ky = np.fft.fftfreq(shape[1]).astype(np.float32)[None, :, None]
    kx = np.fft.rfftfreq(shape[2]).astype(np.float32)[None, None, :]
    squared = kz**2 + ky**2 + kx**2
    squared[0, 0, 0] = 1.0
    kernel = np.float32(1.0 / 3.0) - kz**2 / squared
    kernel[0, 0, 0] = 0.0
    spectrum = fft.rfftn(contrast, shape, workers=-1)
    spectrum *= kernel
    field = fft.irfftn(spectrum, shape, workers=-1)
    field = field[tuple(slice(0, size) for size in contrast.shape)]
    field = _tissue_side(field, air)
    grid = np.indices(field.shape, dtype=np.float32)
    head = background <= 0.5
    basis = np.column_stack([np.ones(head.sum()), *(axis[head] for axis in grid)])
    shim, *_ = np.linalg.lstsq(basis, field[head], rcond=None)
    return (field - shim[0] - np.tensordot(shim[1:], grid, axes=1)).astype(np.float32)


#: Background fraction above which a voxel is air, and the width, in voxels,
#: of the Gaussian weights with which a voxel at the surface of the head
#: takes the field of the tissue beneath it.
_AIR_FRACTION, _SURFACE_REACH = 0.5, 1.5


def _air(background: np.ndarray) -> np.ndarray:
    """Return the fraction of each voxel that is air: the background's at a voxel mostly background and at the 26 around it, none elsewhere."""
    from scipy import ndimage

    beside = ndimage.binary_dilation(
        background > _AIR_FRACTION, structure=np.ones((3, 3, 3), dtype=bool)
    )
    return np.where(beside, background, 0.0).astype(np.float32)


def _tissue_side(field: np.ndarray, air: np.ndarray) -> np.ndarray:
    """Return ``field`` with every voxel that holds both tissue and air, and every voxel of tissue beside air, at the field of the tissue beneath it.

    The field of a voxel of tissue not beside air is kept; the others take
    the mean of those within reach, weighted by a Gaussian ``_SURFACE_REACH``
    voxels wide, or the nearest one where none is within reach. A voxel of
    air alone keeps its field.
    """
    from scipy import ndimage

    cube = np.ones((3, 3, 3), dtype=bool)
    deep = ~ndimage.binary_dilation(air > 0.0, structure=cube)
    if not deep.any():
        return field
    weight = ndimage.gaussian_filter(deep.astype(np.float32), _SURFACE_REACH)
    spread = ndimage.gaussian_filter(np.where(deep, field, 0.0), _SURFACE_REACH)
    beneath = spread / np.maximum(weight, 1e-6)
    out_of_reach = weight < 1e-3
    if out_of_reach.any():
        nearest = ndimage.distance_transform_edt(
            ~deep, return_distances=False, return_indices=True
        )
        beneath = np.where(out_of_reach, field[tuple(nearest)], beneath)
    surface = ~deep & (air < 1.0)
    return np.where(surface, beneath, field).astype(np.float32)


def _cubes(fractions: np.ndarray, step: int) -> np.ndarray:
    """Return the fractions averaged in cubes of ``step`` voxels, the voxels past the last whole cube left out."""
    if step == 1:
        return fractions
    whole = [size // step for size in fractions.shape[:3]]
    kept = fractions[: whole[0] * step, : whole[1] * step, : whole[2] * step]
    blocks = kept.reshape(whole[0], step, whole[1], step, whole[2], step, -1)
    return blocks.mean(axis=(1, 3, 5))

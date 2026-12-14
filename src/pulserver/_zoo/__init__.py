"""The shipped scanner sequences and reconstructions, and the pairs a console reconstructs them with."""

#: The shipped reconstruction plugin a console reconstructs each shipped
#: scanner-sequence plugin with when a scan names none. The stored design and
#: the reconstruction proxy do not read it.
ZOO_PAIRS: dict[str, str] = {
    "bssfp2d": "cine",
    "bssfp3d": "phase_cycles",
    "coronary_mra3d": "coronary",
    "inflow_mra3d": "phase_cycles",
    "epi2d": "epi_2d",
    "epi3d": "epi_3d",
    "fse3d": "pmc",
    "fse_pd3d": "pmc",
    "gre2d": "pics",
    "gre3d": "pics",
    "gre_multiecho2d": "pics",
    "gre_multiecho3d": "qsm",
    "gre_propeller2d": "nufft",
    "gre_radial2d": "nufft",
    "gre_spiral2d": "nufft",
    "gre_stack_of_blades3d": "nufft",
    "gre_stack_of_spirals3d": "nufft",
    "gre_stack_of_stars3d": "nufft",
    "mprage3d": "pmc",
    "mprage_stack_of_spirals3d": "nufft_train",
    "mprage_stack_of_stars3d": "nufft_train",
    "se2d": "pics",
    "se3d": "pics",
    "se_epi_propeller2d": "nufft",
    "se_propeller2d": "nufft",
    "se_radial2d": "nufft",
    "se_spiral2d": "nufft",
    "se_stack_of_blades3d": "nufft",
    "se_stack_of_spirals3d": "nufft",
    "se_stack_of_stars3d": "nufft",
    "zte3d": "nufft",
}

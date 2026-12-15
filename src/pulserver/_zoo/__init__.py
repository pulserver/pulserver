"""The shipped scanner sequences and reconstructions, and the pairs a console reconstructs them with."""

#: The shipped reconstruction plugin a console reconstructs each shipped
#: scanner-sequence plugin with when a scan names none. The stored design and
#: the reconstruction proxy do not read it.
ZOO_PAIRS: dict[str, str] = {
    "bssfp2d": "cine",
    "epi2d": "epi_2d",
    "epi3d": "epi_3d",
    "fse3d": "pics_train_wave",
    "gre2d": "pics",
    "gre3d": "pics_wave",
    "gre_multiecho2d": "pics",
    "gre_multiecho3d": "qsm",
    "gre_radial2d": "pics_noncart",
    "gre_spiral2d": "pics_noncart",
    "gre_stack_of_spirals3d": "pics_noncart",
    "gre_stack_of_stars3d": "pics_noncart",
    "mprage3d": "pics_train_wave",
    "mprage_stack_of_spirals3d": "pics_noncart_train",
    "mprage_stack_of_stars3d": "pics_noncart_train",
    "se2d": "pics",
    "se3d": "pics",
    "se_radial2d": "pics_noncart",
    "se_spiral2d": "pics_noncart",
}

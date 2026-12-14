"""The user CVs of the options the shipped sequences declare, the same in every plugin."""

#: The first user CV a plugin's own controls take, after the shared ones.
OWN = 12

#: The user CV and console name of each option the shipped sequences declare,
#: the same in every plugin, as the keyword arguments of
#: :func:`~pulserver.design.option`: ``option("wave", False, **OPTIONS["wave"])``.
OPTIONS = {
    name: {"user": user, "label": label}
    for user, (name, label) in enumerate(
        (
            ("navigator", "Navigator"),
            ("wave", "Wave-CAIPI"),
            ("refocusing", "Refocusing train"),
            ("ordering", "View order"),
            ("elliptical", "Elliptical sampling"),
            ("flyback", "Flyback"),
            ("variable_density", "Variable density"),
            ("scheme", "Spoke order"),
            ("retrospective", "Retrospective gating"),
        ),
        start=36,
    )
}

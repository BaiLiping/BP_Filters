"""Filter registry used by the Python interface and the simulation runner."""

from .bp_ekf import BPEKF
from .bp_pf import BPPF
from .ett_d import ETTD
from .nebp import NEBP

_CLASSES = {"bp-ekf": BPEKF, "bp-pf": BPPF, "nebp": NEBP, "ett-d": ETTD}
FILTERS = tuple(_CLASSES)
ALIASES = {
    "ekf": "bp-ekf",
    "particle": "bp-pf",
    "bp-particle": "bp-pf",
    "nebpmot": "nebp",
    "nebp-mot": "nebp",
}


def canonical_name(name: str) -> str:
    name = ALIASES.get(name, name)
    if name not in FILTERS:
        raise ValueError(f"Unknown filter {name!r}. Choose from {', '.join(FILTERS)}")
    return name


def make_filter(name: str, **kwargs):
    """Create one independent tracker for one sequence."""
    return _CLASSES[canonical_name(name)](**kwargs)

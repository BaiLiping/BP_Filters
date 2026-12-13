"""Filter registry used by the Python interface and the simulation runner."""

from .bp_ekf import BPEKF
from .bp_pf import BPPF
from .ett import ETT
from .ne_bp import NE_BP

_CLASSES = {"bp-ekf": BPEKF, "bp-pf": BPPF, "ne_bp": NE_BP, "ett": ETT}
FILTERS = tuple(_CLASSES)
ALIASES = {
    "ekf": "bp-ekf",
    "particle": "bp-pf",
    "bp-particle": "bp-pf",
    "nebpmot": "ne_bp",
    "nebp-mot": "ne_bp",
}


def canonical_name(name: str) -> str:
    name = ALIASES.get(name, name)
    if name not in FILTERS:
        raise ValueError(f"Unknown filter {name!r}. Choose from {', '.join(FILTERS)}")
    return name


def make_filter(name: str, **kwargs):
    """Create one independent tracker for one sequence."""
    return _CLASSES[canonical_name(name)](**kwargs)

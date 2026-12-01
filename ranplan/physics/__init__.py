"""Link-budget physics, copied from my own `ranopt` package.

Source: https://github.com/RaulMalik/DTU_Campus_AODT_Optimization (ranopt 0.1.0).
`pathdb`, `antenna` and `network` are the original modules, reformatted to this repository's ruff
settings with their logic untouched. They are the code that was
validated against the NVIDIA AODT ray tracer (Pearson r = 0.988 over 953 links), so they
are kept as the reference implementation that `ranplan.campus` is tested against.
"""

from .antenna import IsotropicPattern, PanelPattern
from .network import Deployment, Metrics, NetworkEvaluator, RadioConfig
from .pathdb import PathDatabase

__all__ = [
    "Deployment",
    "IsotropicPattern",
    "Metrics",
    "NetworkEvaluator",
    "PanelPattern",
    "PathDatabase",
    "RadioConfig",
]

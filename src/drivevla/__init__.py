"""DriveVLA: a Vision-Language-Action driving policy (research, simulation only).

Importing this package must stay lightweight: no torch, transformers or carla
imports at module import time. Heavy dependencies are imported lazily inside
the submodules that need them (see CLAUDE.md, "Dependency isolation").
"""

__version__ = "0.0.1"

SUBPACKAGES = (
    "data",
    "models",
    "training",
    "control",
    "simulation",
    "evaluation",
    "visualization",
    "utils",
)

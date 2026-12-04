"""Ground-truth structural causal model and synthetic data generator."""

from sim.metadata import (
    CONTROLLABLE_VARIABLES,
    SYSTEM_VARIABLES,
    VARIABLE_SPECS,
    VariableSpec,
    get_controllable_variables,
    get_variable_specs,
    is_controllable,
)
from sim.scm import EdgeSpec, GroundTruthSCM

__all__ = [
    "CONTROLLABLE_VARIABLES",
    "SYSTEM_VARIABLES",
    "VARIABLE_SPECS",
    "VariableSpec",
    "EdgeSpec",
    "GroundTruthSCM",
    "get_controllable_variables",
    "get_variable_specs",
    "is_controllable",
]

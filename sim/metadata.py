"""Variable metadata and controllability specifications for the CausalTwin system."""

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple


@dataclass(frozen=True)
class VariableSpec:
    """Metadata describing a single observed variable in the digital twin."""

    name: str
    unit: str
    controllable: bool
    role: str
    baseline: float
    bounds: Tuple[float, float]
    description: str


VARIABLE_SPECS: Dict[str, VariableSpec] = {
    "ambient_temp": VariableSpec(
        name="ambient_temp",
        unit="°C",
        controllable=False,
        role="confounder",
        baseline=24.0,
        bounds=(10.0, 45.0),
        description="Facility ambient temperature; drives both coolant_flow controller and motor_temp.",
    ),
    "load": VariableSpec(
        name="load",
        unit="%",
        controllable=True,
        role="controllable",
        baseline=65.0,
        bounds=(20.0, 100.0),
        description="Operating mechanical/electrical load percentage.",
    ),
    "coolant_flow": VariableSpec(
        name="coolant_flow",
        unit="L/min",
        controllable=True,
        role="controllable",
        baseline=50.0,
        bounds=(20.0, 85.0),
        description="Active coolant circulation rate; confounded by ambient_temp.",
    ),
    "pressure": VariableSpec(
        name="pressure",
        unit="bar",
        controllable=False,
        role="sensor",
        baseline=4.5,
        bounds=(1.5, 9.0),
        description="Internal manifold hydraulic pressure.",
    ),
    "power_draw": VariableSpec(
        name="power_draw",
        unit="kW",
        controllable=False,
        role="sensor",
        baseline=120.0,
        bounds=(40.0, 220.0),
        description="Total motor electrical power consumption.",
    ),
    "bearing_wear": VariableSpec(
        name="bearing_wear",
        unit="idx",
        controllable=False,
        role="state",
        baseline=20.0,
        bounds=(5.0, 95.0),
        description="Cumulative bearing degradation index.",
    ),
    "vibration": VariableSpec(
        name="vibration",
        unit="mm/s",
        controllable=False,
        role="sensor",
        baseline=2.5,
        bounds=(0.5, 12.0),
        description="Shaft RMS vibration amplitude.",
    ),
    "motor_temp": VariableSpec(
        name="motor_temp",
        unit="°C",
        controllable=False,
        role="sensor",
        baseline=70.0,
        bounds=(40.0, 125.0),
        description="Stator winding temperature.",
    ),
    "fan_noise": VariableSpec(
        name="fan_noise",
        unit="dB",
        controllable=True,
        role="spurious_trap",
        baseline=55.0,
        bounds=(30.0, 95.0),
        description="Acoustic baffle / fan noise level; downstream symptom of motor_temp with zero causal effect on failure.",
    ),
    "failure": VariableSpec(
        name="failure",
        unit="prob",
        controllable=False,
        role="target",
        baseline=0.0,
        bounds=(0.0, 1.0),
        description="Binary failure event driven by logistic hazard of lagged motor_temp, vibration, and bearing_wear.",
    ),
}

SYSTEM_VARIABLES: List[str] = list(VARIABLE_SPECS.keys())
CONTROLLABLE_VARIABLES: List[str] = [
    name for name, spec in VARIABLE_SPECS.items() if spec.controllable
]


def get_variable_specs() -> Dict[str, VariableSpec]:
    """Return a copy of the variable specification mapping."""
    return dict(VARIABLE_SPECS)


def get_controllable_variables() -> List[str]:
    """Return ordered list of controllable variable names."""
    return list(CONTROLLABLE_VARIABLES)


def is_controllable(variable: str) -> bool:
    """Return True if the named variable can be directly intervened on."""
    if variable not in VARIABLE_SPECS:
        raise KeyError(f"Unknown variable: {variable}")
    return VARIABLE_SPECS[variable].controllable


DEFAULT_ENGINE_FILES: Tuple[str, ...] = (
    "sim/scm.py",
    "sim/metadata.py",
    "ingest/pipeline.py",
    "discovery/pcmci.py",
    "dynamic/tracker.py",
    "inference/structural.py",
    "inference/intervention.py",
    "recommend/optimizer.py",
    "confidence/bootstrap.py",
)


def compute_code_fingerprint(files: Sequence[str] = DEFAULT_ENGINE_FILES) -> str:
    """Return a short SHA-256 hash of engine source files for cache invalidation."""
    root = Path(__file__).resolve().parent.parent
    h = hashlib.sha256()
    for rel in files:
        p = root / rel
        if p.exists():
            h.update(rel.encode("utf-8"))
            h.update(p.read_bytes())
    return h.hexdigest()[:16]

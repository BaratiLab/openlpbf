"""Machine presets: chamber, laser, recoater and gas settings."""
from __future__ import annotations
from dataclasses import dataclass


@dataclass(frozen=True)
class Machine:
    name: str
    max_power: float                          # W
    beam_diameter: float                      # m, D4-sigma (1/e^2) at focus
    build_volume: tuple[float, float, float]  # m (x, y, z)
    max_scan_speed: float                     # m/s
    jump_speed: float                         # m/s, laser-off repositioning
    recoat_time: float                        # s per layer
    recoater: str                             # "blade" or "roller"
    gas: str
    exposure: str                             # "continuous" or "modulated"
    source: str


_MACHINES = {
    "eos_m290": Machine(
        name="eos_m290", max_power=400.0, beam_diameter=100e-6,
        build_volume=(0.250, 0.250, 0.325), max_scan_speed=7.0, jump_speed=7.0,
        recoat_time=10.0, recoater="blade", gas="argon", exposure="continuous",
        source="Nominal published EOS M 290 specifications; recoat time is an assumed "
               "typical value. Verify against the machine in use.",
    ),
}


def list_machines() -> list[str]:
    return sorted(_MACHINES)


def get_machine(name: str) -> Machine:
    key = str(name).strip().lower().replace(" ", "_").replace("-", "_")
    if key not in _MACHINES:
        raise KeyError(f"Unknown machine {name!r}. Available: {', '.join(list_machines())}")
    return _MACHINES[key]

"""Material database (constant effective properties, fast tier)."""
from __future__ import annotations
from dataclasses import dataclass

_MPN = "MeltpoolNet (Akbari et al., Addit. Manuf. 55, 102817, 2022)"


@dataclass(frozen=True)
class Material:
    name: str
    density: float          # kg/m^3
    specific_heat: float    # J/(kg K)
    conductivity: float     # W/(m K)
    melting_point: float    # K
    boiling_point: float    # K (approximate handbook value)
    absorptivity: float     # effective, dimensionless; default until calibrated
    source: str

    @property
    def diffusivity(self) -> float:
        """Thermal diffusivity k / (rho cp), m^2/s."""
        return self.conductivity / (self.density * self.specific_heat)


_MATERIALS = {
    "316L": Material("316L", 8000.0, 500.0, 16.3, 1688.0, 3090.0, 0.33, _MPN),
    "Ti-6Al-4V": Material("Ti-6Al-4V", 4470.5, 561.5, 7.2, 1922.0, 3560.0, 0.26, _MPN),
    "IN718": Material("IN718", 8190.0, 435.0, 11.2, 1673.0, 3190.0, 0.178, _MPN),
}
_ALIASES = {"ss316l": "316L", "316l": "316L", "ti64": "Ti-6Al-4V", "ti-6al-4v": "Ti-6Al-4V",
            "in718": "IN718", "inconel 718": "IN718", "inconel718": "IN718"}


def list_materials() -> list[str]:
    return sorted(_MATERIALS)


def get_material(name: str) -> Material:
    key = _ALIASES.get(str(name).strip().lower())
    if key is None:
        raise KeyError(f"Unknown material {name!r}. Available: {', '.join(list_materials())}")
    return _MATERIALS[key]

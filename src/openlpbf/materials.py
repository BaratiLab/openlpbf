"""Material database (constant effective properties, fast tier)."""
from __future__ import annotations
from dataclasses import dataclass, replace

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
    # Optional two-point table: ((T_cold, rho, cp, k), (T_hot, rho, cp, k)).
    table: tuple | None = None
    table_source: str = ""
    temperature: float | None = None   # K at which rho, cp, k were evaluated; None = tabulated constants
    # Effective absorptivity calibrated with near-melting properties, and where it came from.
    hot_absorptivity: float | None = None
    hot_absorptivity_source: str = ""
    # Elastic constants: approximate handbook room-temperature values for wrought or as-built material.
    latent_heat: float | None = None      # J/kg, latent heat of fusion (approximate handbook value)
    # Liquid-metal properties for the melt-pool flow solver; approximate literature values, alloy and
    # impurity dependent (the surface-tension coefficient in particular changes sign with sulphur content).
    viscosity: float | None = None        # Pa s
    surface_tension: float | None = None  # N/m at the melting point
    dgamma_dT: float | None = None        # N/(m K)
    latent_heat_vapor: float | None = None  # J/kg
    molar_mass: float | None = None       # kg/mol
    youngs_modulus: float | None = None   # Pa
    poisson_ratio: float | None = None

    @property
    def diffusivity(self) -> float:
        """Thermal diffusivity k / (rho cp), m^2/s."""
        return self.conductivity / (self.density * self.specific_heat)

    def at(self, temperature: float) -> "Material":
        """Copy with density, specific heat and conductivity at ``temperature`` (K).

        Linear interpolation in the two-point table, clamped to its ends.
        A material without a table is returned unchanged.
        """
        if self.table is None:
            return self
        (t0, r0, c0, k0), (t1, r1, c1, k1) = self.table
        w = min(max((temperature - t0) / (t1 - t0), 0.0), 1.0)
        return replace(self, density=r0 + w * (r1 - r0), specific_heat=c0 + w * (c1 - c0),
                       conductivity=k0 + w * (k1 - k0), temperature=float(temperature))

    def near_melting(self) -> "Material":
        """Properties at the melting point, with the absorptivity calibrated for them.

        A material without a property table is returned unchanged.
        """
        hot = self.at(self.melting_point)
        if self.table is not None and self.hot_absorptivity is not None:
            hot = replace(hot, absorptivity=self.hot_absorptivity)
        return hot


_CAL = ("fit of steady Eagar-Tsai depth and width to {} conduction-mode MeltpoolNet rows, "
        "2026-12-07 (scripts/validate_meltpoolnet.py)")
_HEM = "Hemmasian et al., Addit. Manuf. Lett. 5, 2023 (arXiv:2207.12259), Tables A.3 and A.4"

_MATERIALS = {
    "316L": Material("316L", 8000.0, 500.0, 16.3, 1688.0, 3090.0, 0.33, _MPN,
                     table=((298.0, 7950.0, 470.0, 13.4), (1923.0, 7249.0, 726.0, 29.0)),
                     table_source=_HEM, hot_absorptivity=0.44, hot_absorptivity_source=_CAL.format(66),
                     youngs_modulus=190e9, poisson_ratio=0.30, latent_heat=2.7e5,
                     viscosity=6.0e-3, surface_tension=1.7, dgamma_dT=-4.0e-4, latent_heat_vapor=6.1e6, molar_mass=0.0558),
    "Ti-6Al-4V": Material("Ti-6Al-4V", 4470.5, 561.5, 7.2, 1922.0, 3560.0, 0.26, _MPN,
                          table=((298.0, 4420.0, 546.0, 7.0), (1923.0, 3920.0, 831.0, 33.4)),
                          table_source=_HEM, hot_absorptivity=0.38, hot_absorptivity_source=_CAL.format(63),
                          youngs_modulus=110e9, poisson_ratio=0.34, latent_heat=2.86e5,
                          viscosity=4.0e-3, surface_tension=1.5, dgamma_dT=-2.8e-4, latent_heat_vapor=8.9e6, molar_mass=0.0469),
    "IN718": Material("IN718", 8190.0, 435.0, 11.2, 1673.0, 3190.0, 0.178, _MPN,
                      youngs_modulus=200e9, poisson_ratio=0.29, latent_heat=2.1e5,
                      viscosity=7.0e-3, surface_tension=1.85, dgamma_dT=-1.1e-4, latent_heat_vapor=6.4e6, molar_mass=0.0578),
    "IN625": Material("IN625", 8440.0, 560.0, 16.0, 1623.0, 3000.0, 0.43,
                      "properties and absorptivity listed by Gan et al., Integr. Mater. Manuf. Innov. 8 (2019), Table 1 "
                      "(absorptivity fitted there to one bare-plate track; melting point is the liquidus)",
                      table=((298.0, 8440.0, 411.0, 9.4), (1563.0, 8440.0, 720.0, 30.1)),
                      table_source="linear solid-property fits of Gan et al. (2019), Table 1",
                      youngs_modulus=208e9, poisson_ratio=0.28, latent_heat=2.9e5,
                      viscosity=7.0e-3, surface_tension=1.8, dgamma_dT=-2.0e-5, latent_heat_vapor=6.4e6, molar_mass=0.0598),
}
_ALIASES = {"in625": "IN625", "inconel 625": "IN625", "inconel625": "IN625", "ss316l": "316L", "316l": "316L", "ti64": "Ti-6Al-4V", "ti-6al-4v": "Ti-6Al-4V",
            "in718": "IN718", "inconel 718": "IN718", "inconel718": "IN718"}


def list_materials() -> list[str]:
    return sorted(_MATERIALS)


def get_material(name: str) -> Material:
    key = _ALIASES.get(str(name).strip().lower())
    if key is None:
        raise KeyError(f"Unknown material {name!r}. Available: {', '.join(list_materials())}")
    return _MATERIALS[key]

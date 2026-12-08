"""Scan-path data model shared by the slicer, the G-code reader and the build loop."""
from __future__ import annotations
from dataclasses import dataclass, field
import math


def _positive(**kwargs) -> None:
    for key, value in kwargs.items():
        if not (isinstance(value, (int, float)) and math.isfinite(value) and value > 0):
            raise ValueError(f"{key} must be a positive finite number, got {value!r}")


@dataclass(frozen=True)
class ScanVector:
    start: tuple[float, float]   # m
    end: tuple[float, float]     # m
    power: float                 # W
    speed: float                 # m/s
    kind: str = "hatch"          # "hatch" or "contour"

    @property
    def length(self) -> float:
        return math.hypot(self.end[0] - self.start[0], self.end[1] - self.start[1])


@dataclass
class Layer:
    index: int
    z: float                     # m, top of the layer
    vectors: list[ScanVector] = field(default_factory=list)
    hatch_angle_deg: float = 0.0

    @property
    def scan_length(self) -> float:
        return sum(v.length for v in self.vectors)

    @property
    def jump_length(self) -> float:
        return sum(math.hypot(b.start[0] - a.end[0], b.start[1] - a.end[1])
                   for a, b in zip(self.vectors, self.vectors[1:]))

    def scan_time(self, jump_speed: float = 7.0) -> float:
        return sum(v.length / v.speed for v in self.vectors) + self.jump_length / jump_speed


@dataclass(frozen=True)
class ProcessParams:
    power: float                       # W
    speed: float                       # m/s
    hatch_spacing: float               # m
    layer_thickness: float             # m
    rotation_deg: float = 67.0         # hatch rotation between layers
    contours: int = 1
    beam_compensation: float | None = None   # m; None = half the machine beam diameter
    strategy: str = "meander"          # "meander", "stripes" or "islands"
    stripe_width: float = 5e-3         # m, for "stripes"
    island_size: float = 5e-3          # m, for "islands"

    def __post_init__(self):
        _positive(power=self.power, speed=self.speed, hatch_spacing=self.hatch_spacing,
                  layer_thickness=self.layer_thickness)
        if self.contours < 0:
            raise ValueError(f"contours must be >= 0, got {self.contours!r}")
        if self.strategy not in ("meander", "stripes", "islands"):
            raise ValueError(f"strategy must be 'meander', 'stripes' or 'islands', got {self.strategy!r}")
        _positive(stripe_width=self.stripe_width, island_size=self.island_size)

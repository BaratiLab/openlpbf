"""G-code reader.

Segmentation logic adapted from the Barati Farimani Lab's ``amdt`` package
(GCodeSegmenter; Peter Pak and Francis Ogoke; MIT). Rewritten without the
``pygcode`` dependency. Linear moves with a positive E word are scan vectors,
other moves are jumps, and a Z change starts a new layer.
"""
from __future__ import annotations
import re
from pathlib import Path

from .scanpath import Layer, ScanVector, _positive

_WORD = re.compile(r"([XYZEF])\s*(-?\d+\.?\d*(?:[eE][-+]?\d+)?)")


def read_gcode(source, power: float, speed: float, units: float = 1e-3) -> list[Layer]:
    """Read G0/G1 moves from a path or a G-code string into layers.

    ``units`` is the length of one G-code unit in m (default mm).
    """
    _positive(power=power, speed=speed)
    text = str(source)
    if "\n" not in text and Path(text).is_file():
        text = Path(text).read_text()
    pos = {"X": 0.0, "Y": 0.0, "Z": 0.0}
    layers: list[Layer] = []
    current: Layer | None = None
    for raw in text.splitlines():
        line = raw.split(";", 1)[0].strip().upper()
        if not re.match(r"G0*[01](\s|$)", line):
            continue
        words = {k: float(v) for k, v in _WORD.findall(line)}
        new = {**pos, **{k: words[k] for k in "XYZ" if k in words}}
        if "Z" in words and words["Z"] != pos["Z"]:
            current = Layer(index=len(layers), z=words["Z"] * units)
            layers.append(current)
        moved = (new["X"], new["Y"]) != (pos["X"], pos["Y"])
        if moved and words.get("E", 0.0) > 0.0:
            if current is None:
                current = Layer(index=0, z=pos["Z"] * units)
                layers.append(current)
            current.vectors.append(ScanVector((pos["X"] * units, pos["Y"] * units),
                                              (new["X"] * units, new["Y"] * units),
                                              power, speed, "hatch"))
        pos = new
    return layers

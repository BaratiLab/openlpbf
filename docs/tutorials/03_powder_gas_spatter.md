# Tutorial 3: powder spreading, gas flow and spatter

## Spread a layer

```python
import openlpbf as ol
patch = ol.spread_patch_3d(gap=120e-6, length=0.6e-3, width=0.2e-3, recoater=ol.Recoater(speed=0.03))
patch.packing_fraction, patch.coverage, patch.roughness
bed = ol.sample_layer(patch, extent=(0.25, 0.25))      # packing map over the whole plate
```

A run takes minutes. Blade speed matters a great deal: a cohesionless powder
over a bare plate loses more than half its layer at 100 mm/s, in this model and
in the Meier et al. (2019) reference.

## Gas flow

```python
flow = ol.gas_profile(ol.get_machine("eos_m290"), speed=2.0)     # prescribed profile, instant
from openlpbf.detailed import solve_chamber
solved = solve_chamber(speed=2.0)                                  # 2D solve, about 15 s
```

Both expose `velocity(points)`.

## Spatter

```python
res = build.spatter(flow=solved, seed=1)
res.fraction_on_plate, res.fraction_on_part, res.sites      # sites: oversize spatter on the next layer
```

The ejection rates, sizes and angles are assumed, and the choice of gas-flow
model changes the share landing on the plate several-fold. Use the result to
compare layouts and gas settings, not as an absolute count.

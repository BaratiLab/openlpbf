# Tutorial 2: melt pool models and the process map

Three melt-pool models share one call:

```python
import openlpbf as ol
steel = ol.get_material("316L")

fast = ol.melt_pool(steel, 200, 0.8, 100e-6)                         # Eagar-Tsai + keyhole scaling, milliseconds
cond = ol.melt_pool(steel, 200, 0.8, 100e-6, model="conduction")     # Eagar-Tsai alone
num = ol.melt_pool(steel, 200, 0.8, 100e-6, model="enthalpy")        # numerical, latent heat, about 10 s
```

Each returns a `MeltPool` whose `tier` says which model made it. On measured
single tracks the numerical model is not more accurate than Eagar-Tsai; use it
when you need latent heat, variable properties or the temperature field.

A process map evaluates the fast model and the defect criteria on a grid:

```python
import numpy as np
pm = ol.process_map("316L", np.linspace(60, 380, 17), np.linspace(0.2, 2.4, 23),
                    beam_diameter=100e-6, hatch_spacing=100e-6, layer_thickness=40e-6, absorptivity=0.44)
pm.plot()                    # regimes and depth contours
pm.fastest_desirable()       # (power, speed)
```

The lack-of-fusion boundary is the Tang et al. criterion. The keyhole boundary
(keyhole number above 6) is not validated; treat that edge of the window as a guide.

For laser absorption itself, `openlpbf.detailed.absorb_in_powder` and
`absorb_in_cavity` trace rays through a spread layer or a conical cavity.

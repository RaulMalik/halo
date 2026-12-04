---
license: apache-2.0
pretty_name: DTU Ballerup campus ray paths (AODT)
tags:
- telecommunications
- ray-tracing
- halo
---

# DTU Ballerup campus ray paths

Made for the White Circle Halo Competition, track `ft-gemma`. Team lead: @RaulMalik.

This is the propagation data my mast-planning environment scores plans with. The environment and the code that
reads these files are in [RaulMalik/halo](https://github.com/RaulMalik/halo) under `ranplan/`.

I built a 3D model of the DTU Ballerup campus (a 645 m building, 5,912 meshes, ITU-R P.2040 materials)
and traced it once in NVIDIA Aerial Omniverse Digital Twin 1.4.1 at 3.6 GHz, from 99 candidate mast
positions on a 40 m lattice to 319 measurement points on a 20 m grid (151 outdoor, 168 indoor).

## Files (`ballerup-free/`)

| File | Rows | Columns |
|---|---|---|
| `paths.parquet` | 184,202 | `site`, `point`, `gain`, `departure_az`, `departure_el`, `length`, `bounces` |
| `sites.parquet` | 99 | `site`, `x`, `y`, `z`, `name` |
| `points.parquet` | 319 | `point`, `x`, `y`, `z`, `reached`, `indoor` |

Each path stores its gain with near-isotropic antennas and its departure direction at the mast, so any
antenna pointing can be evaluated afterwards by re-weighting paths with a 3GPP TR 38.901 panel pattern.
Across 953 links the path-sum gains match the simulator's own channel gains at Pearson r = 0.988.

Absolute received power is not calibrated; comparisons between plans are what the data supports.

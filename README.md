# Astrometric Selection Function Inversion

Ben Pennell, MPIA

November 2nd, 2026

Visualiser 0.2.0 $\\$
D2DS 0.1.0

---

```
/orbit_visualiser
/D2DS
```

## Visualiser
`/orbit_visualiser/visualiser.py` is a python script which uses `PyQt6` to create a GUI where you can play around with how an orbit defined by campbell elements looks in 3D-space and projected on-sky, as well with an approximator for the "orbit area" which can be seen as something like a "score" for how good that orbit would be to fit models to.

Additionally, you can set how long the baseline is relative to the orbit, to see how coverage of the orbit changes with how its sampled.

## D2DS: automatic volume-correction for large samples 
You can volume-correct a set of observatons by comparing their distribution to what would be expected for a homogenous distribution. For an isotropic galaxy, this means that the number of sources within a given shell at distance $d$ with width $\text{d}s$ is proportional to $d^2 \text{d}s$.

`/D2DS/SyntheticExample.ipynb` shows the basic machinery on synthetic solar-type stars with stellar companions, and shows how the eccentricity and mass ratio can be somewhat reconstructed

`/D2DS/DR3_Eccentricities.ipynb` shows the reconstructed eccentricity distribution for the real set of binaries with effectively invisible companions in ${\it Gaia}$ DR3's NSS catalogue, and how there appear to be period and primary mass dependencies
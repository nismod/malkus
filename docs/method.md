# Tropical-cyclone wind and hazard modelling method

This document describes the equations and modelling choices currently implemented
in malkus. Distances, pressures and speeds in the equations use SI units unless
stated otherwise. The model reconstructs a time-dependent wind field from a
prescribed cyclone track; it does not evolve the cyclone dynamically.
Coordinates and headings are converted to radians for trigonometric evaluation;
angles carrying a degree symbol are expressed in degrees.

The calculation proceeds from individual track observations to event footprints
and then to return-period maps. Each storm track is first interpolated in time
or distance, and its movement supplies a translation speed and heading. At each
interpolated timestep, the eye position, maximum wind speed, radius to maximum
winds and pressure determine a wind field at the evaluation locations. The
wind-speed calculation can be summarised as:

```math
\begin{aligned}
V_{\max,\mathrm{input}}
&\longrightarrow V_{\max,s}
\longrightarrow V_{\mathrm{rot},s}
\longrightarrow V_{\mathrm{rot},\mathrm{nat}}
\longrightarrow G(r)\\
&\longrightarrow D(\mathbf{x})\left[G(r)\widehat{\mathbf{t}}+d(r)\mathbf{a}_{\mathrm{nat}}\right]
\longrightarrow (u_s,v_s)
\longrightarrow W_s
\end{aligned}
```

Here $\mathbf{x}$ is an evaluation location, $t$ is time and $r$ is the distance
from $\mathbf{x}$ to the current storm eye. Time and location arguments are
suppressed in parts of the chain for readability. Subscripts $s$ and $g$ denote
surface and gradient level; $\mathrm{nat}$ denotes the chosen wind profile's
native level. The indices $e$ and $y$ identify a storm event and catalogue
year, while $T$ is a return period in years. Bold symbols are vectors; the
maximum-wind parameters, radial profile speeds and hazard-map values are
scalars.

Surface winds are nominally at 10 m above ground. Gradient winds represent the
flow above the surface-friction layer. The gradient-reference height used for
surface conversion is an effective model parameter, rather than a height
obtained from a resolved atmospheric boundary layer.

The stages to compute the surface winds are as follows:

- **Express the supplied maximum at the surface.**
   $V_{\max,\mathrm{input}}$ is the maximum wind reported by the track catalogue.
   Its declared vertical level determines the conversion to $V_{\max,s}$.
   Surface inputs need no level conversion; gradient inputs are divided by
   $s_{\mathrm{sg}}=V_g/V_s$, the `surf_to_grad` multiplier.

- **Separate rotation from the background flow.**
   Storm motion supplies a reference surface background vector
   $\mathbf{a}_s$ through the Lin–Chavas parameterization. For earth-relative
   input maxima, subtract its untapered magnitude to obtain the surface
   rotational maximum $V_{\mathrm{rot},s}$. Eye-relative inputs skip this
   subtraction. This is a scalar approximation for separating the two
   contributions to the supplied maximum.

- **Evaluate the radial vortex profile.**
   Convert $V_{\mathrm{rot},s}$ to the profile's native level to obtain the
   maximum-wind parameter $V_{\mathrm{rot},\mathrm{nat}}$.
   For the default Holland (1980) gradient-level profile,
   $V_{\mathrm{rot},\mathrm{nat}}=s_{\mathrm{sg}}V_{\mathrm{rot},s}$.
   Together with central and environmental pressures, latitude and the
   radius-to-maximum-winds parameter, this sets $G(r)$: the rotational wind
   speed at distance $r$ from the eye, at the profile's native level.

- **Assemble the total surface vector.**
   The unit vector $\widehat{\mathbf{t}}$ gives the local cyclonic tangential
   direction, so $G(r)\widehat{\mathbf{t}}$ is the vortex velocity. The
   background $\mathbf{a}_{\mathrm{nat}}$ is expressed at the same native level;
   for a gradient profile,
   $\mathbf{a}_{\mathrm{nat}}=s_{\mathrm{sg}}\mathbf{a}_s$. The
   dimensionless taper $d(r)$ makes that background contribution decrease
   with distance from the eye. Add the two vectors, then multiply their sum
   by the dimensionless surface factor $D(\mathbf{x})$. With roughness
   downscaling, $D$ depends on local roughness and the reference heights;
   without an explicit downscaler it is $1/s_{\mathrm{sg}}$ for a gradient
   profile. Surface-native profiles use $D=1$. The resulting $u_s$ and $v_s$
   are earth-relative eastward and northward surface velocities.

With the surface winds (for many events), we compute event footprints, annual
maxima and then return period maps:

```math
\begin{aligned}
W_s
\longrightarrow F_e(\mathbf{x})
\longrightarrow M_y(\mathbf{x})
\longrightarrow W_T(\mathbf{x})
\end{aligned}
```

- **Reduce the timestep winds to an event footprint.**
   Form the instantaneous surface speed $W_s(\mathbf{x},t)=\sqrt{u_s^2+v_s^2}$
   from simultaneous vector components.  Then calculate the footprint,
   $F_e(\mathbf{x})=\max_{t\in e}W_s(\mathbf{x},t)$ for each storm.  Every
   evaluation location retains its own maximum over the event; these maxima can
   occur at different times (the timestep vectors may also be saved).

- **Convert the catalogue of footprints to return-period maps.**
   Group events by catalogue year and take the largest footprint value at each
   location to obtain $M_y(\mathbf{x})$, the annual maximum. Rank these annual
   maxima and interpolate their empirical return periods to obtain
   $W_T(\mathbf{x})$, the surface wind speed assigned to a $T$-year return period.
   Its nominal annual exceedance probability is $1/T$, subject to the catalogue
   exposure and empirical-range limitations described in section 8.

The sections below expand on the above process.

## 1. Inputs, units and wind conventions

Each track observation provides the eye position $(\lambda_c,\phi_c)$, UTC time,
maximum wind speed $V_{\max,\mathrm{input}}$, radius-to-maximum-winds parameter
$R_m$, central pressure $p_c$, basin, event ID and catalogue year.

Two independent conventions describe input winds:

| Convention | Values | Meaning |
|---|---|---|
| Vertical level, `WindLevel` | `surface`, `gradient` | Height regime of the supplied maximum speed |
| Reference frame, `WindSpeedReference` | `earth_relative`, `eye_relative` | Whether the supplied maximum includes the background contribution represented by storm motion |

`TrackSet.wind_level` defaults to surface. The configured source conventions are
earth-relative for IBTrACS, IRIS and STORM, and eye-relative for CHAZ and Emanuel.
Custom sources require an explicit reference frame before wind generation.
These are catalogue interpretation rules in
[source.py](../src/malkus/tracks/source.py), not estimates inferred from track
values.

Every profile declares its native level through `WindProfile.wind_level`.
Holland (1980) is declared gradient-level. Final timestep fields, footprints and
newly generated return-period maps are surface quantities; final vector fields
are earth-relative.

## 2. Track interpolation and translation

### 2.1 Sampling the track

[interpolate.py](../src/malkus/wind/interpolate.py) supports two sampling schemes.
Both skip interpolation between consecutive track fixes more than 12 hours apart.

**Fixed temporal frequency.** The default API frequency is one hour. Original
timestamps and regularly spaced target timestamps are combined, and latitude,
longitude, central pressure, maximum wind speed and radius are interpolated with
pandas `method="linear"`. For a scalar $X$, the implemented interpolation is

```math
X_j=(1-\eta_j)X_a+\eta_jX_b,
\qquad
\eta_j=\frac{j-a}{b-a},
```

where $a,j,b$ are row positions in the combined timestamp index. Thus the
weights are based on row position; they equal elapsed-time weights when that
combined index is uniformly spaced. Positions are interpolated in longitude and
latitude, rather than along geodesics. Output timestamps follow the requested
regular sequence; an off-sequence final observation is not automatically added.
Other columns are forward/backward filled on the target sequence.

**Adaptive spatial spacing.** When `interpolation_spacing_factor` is supplied,
it takes precedence over temporal frequency. Along-track distances and
intermediate eye positions use WGS84 ellipsoidal geodesics. The target spacing is
approximately

```math
\Delta \ell \simeq \kappa_R R_m,
```

where $\kappa_R>0$ is the spacing factor and the local radius varies along the
track. The shell runners default to $\kappa_R=0.3$. Meteorological variables and
time are interpolated linearly in the fractional distance along each source
segment. Both track endpoints are retained.

The adaptive scheme concentrates evaluations around smaller vortices and changes
the number of saved timesteps. It is a sampling rule, not a physical adjustment
to cyclone intensity.

### 2.2 Motion

For consecutive interpolated eye positions, let $d_k$ and $\psi_k$ be the
WGS84 geodesic distance and initial forward heading. Headings are clockwise from
north. Translation speed is

```math
C_k=\frac{d_k}{t_{k+1}-t_k}.
```

The last observation repeats the preceding segment's speed and heading. A
single-observation event is treated as stationary, with zero heading and speed.

## 3. Surface background wind and rotational maximum

### 3.1 Lin–Chavas background vector

The reference surface background-flow parameterization follows the empirical
storm-motion relationship discussed by
[Lin and Chavas (2012)](https://agupubs.onlinelibrary.wiley.com/doi/full/10.1029/2011JD017126).
The code uses a fixed speed fraction and rotation angle:

```math
\alpha_a=0.56,
\qquad
\delta_a=19.2^\circ,
\qquad
h=
\begin{cases}
+1,&\phi_c\geq0,\\
-1,&\phi_c<0.
\end{cases}
```

For storm heading $\psi$, define the surface-background heading and magnitude

```math
\psi_a=\psi-h\delta_a,
\qquad
A=\alpha_a C.
```

The untapered eastward and northward components are

```math
\mathbf{a}_s=
\begin{pmatrix}
a_u\\a_v
\end{pmatrix}
=
A
\begin{pmatrix}
\sin\psi_a\\
\cos\psi_a
\end{pmatrix}.
```

Thus the background is slower than the eye motion and is rotated counterclockwise
in the Northern Hemisphere, with the sign reversed in the Southern Hemisphere.
The code's complex representation is $a_u+\mathrm{i}a_v$.
See [advection.py](../src/malkus/wind/advection.py).

### 3.2 Level conversion and removal of background magnitude

Define the configurable surface-to-gradient multiplier `surf_to_grad` by

```math
s_{\mathrm{sg}}
\equiv
\frac{V_g}{V_s},
\qquad
s_{\mathrm{sg}}\geq1,
\qquad
s_{\mathrm{sg,default}}=\frac{1}{0.85}\simeq1.17647.
```

The effective gradient-level background is

```math
\mathbf{a}_g=s_{\mathrm{sg}}\mathbf{a}_s.
```

This speed conversion retains the Lin–Chavas direction. It is a reference-level
approximation, rather than a resolved calculation of vertical wind turning.

Input maximum speeds are first expressed at the surface:

```math
V_{\max,s}=
\begin{cases}
V_{\max,\mathrm{input}},&\text{surface input},\\
V_{\max,\mathrm{input}}/s_{\mathrm{sg}},&\text{gradient input}.
\end{cases}
```

The surface rotational maximum parameter is then

```math
V_{\mathrm{rot},s}=
\begin{cases}
V_{\max,s}-A,&\text{earth-relative input},\\
V_{\max,s},&\text{eye-relative input}.
\end{cases}
```

This subtraction uses the **untapered scalar magnitude** $A$. It is an
approximation for separating the vortex and background from a supplied maximum;
it is not a vector inversion of an observed wind field.

The profile receives the rotational maximum-wind parameter

```math
V_{\mathrm{rot},\mathrm{nat}}=
\begin{cases}
s_{\mathrm{sg}}V_{\mathrm{rot},s},&\text{gradient-native profile},\\
V_{\mathrm{rot},s},&\text{surface-native profile}.
\end{cases}
```

For example, a surface, earth-relative maximum of $50\ \mathrm{m\,s^{-1}}$
and translation speed of $5\ \mathrm{m\,s^{-1}}$ give

```math
A=2.8\ \mathrm{m\,s^{-1}},
\qquad
V_{\mathrm{rot},\mathrm{nat}}=\frac{1}{0.85}(50-2.8)
\simeq55.53\ \mathrm{m\,s^{-1}}
```

for Holland (1980). When $V_{\mathrm{rot},s}\leq0$, profile evaluation is skipped
and rotational winds are set to zero. The background follows the same native-level
conversion and surface scaling used when rotation is present.

## 4. Holland (1980) radial profile

Holland (1980) is gradient-native, so the overview's radial speed $G(r)$ is
written $G_g(r)$ in this section. Its input $V_{\mathrm{rot},\mathrm{nat}}$ is
the gradient-level rotational maximum-wind parameter, passed as `v_max_ms` in
the code.

### 4.1 Pressure and gradient-wind interpretation

The physical starting point of
[Holland (1980)](https://journals.ametsoc.org/abstract/journals/mwre/108/8/1520-0493_1980_108_1212_aamotw_2_0_co_2.xml)
is an axisymmetric pressure distribution and gradient-wind balance. Write

```math
\Delta p=p_e-p_c>0,
\qquad
Q(r)=\left(\frac{R_m}{r}\right)^B,
\qquad
p(r)=p_c+\Delta p\,\exp[-Q(r)].
```

The pressure distribution explains the wind formula; the current wind pipeline
does not save a radial pressure field. For a positive cyclonic speed and Coriolis
magnitude $f$, gradient-wind balance gives

```math
\frac{V^2}{r}+fV=\frac{1}{\rho}\frac{\mathrm{d}p}{\mathrm{d}r}.
```

Solving for the cyclonic wind speed and clipping negative values to zero gives

```math
G_g(r)=
\max\left[
0,\;
\sqrt{
\frac{B\Delta p}{\rho}Q(r)e^{-Q(r)}
+\left(\frac{fr}{2}\right)^2
}
-\frac{fr}{2}
\right],
\qquad r>0.
```

### 4.2 Constants and normalisation

[profiles.py](../src/malkus/wind/profiles.py) uses a single density per timestep,
estimated from the central pressure with a fixed temperature:

```math
\rho=\frac{p_c M_{\mathrm{air}}}{R_uT_a},
\qquad
M_{\mathrm{air}}=0.02897\ \mathrm{kg\,mol^{-1}},
\qquad
R_u=8.314\ \mathrm{J\,mol^{-1}\,K^{-1}},
\qquad
T_a=293.0\ \mathrm{K}.
```

The implemented Coriolis magnitude and shape parameter are

```math
\Omega=\frac{2\pi}{86400\ \mathrm{s}},
\qquad
f=\left|2\Omega\sin\phi_c\right|,
\qquad
B=\frac{e\rho\left(V_{\mathrm{rot},\mathrm{nat}}^2+fV_{\mathrm{rot},\mathrm{nat}}R_m\right)}{\Delta p}.
```

Substituting this shape parameter into the wind equation gives the profile
directly in terms of the prescribed gradient-level rotational parameter
$V_{\mathrm{rot},\mathrm{nat}}$:

```math
G_g(r)=
\max\left[
0,\;
\sqrt{
\left(V_{\mathrm{rot},\mathrm{nat}}^2+fV_{\mathrm{rot},\mathrm{nat}}R_m\right)
\left(\frac{R_m}{r}\right)^B
\exp\left[1-\left(\frac{R_m}{r}\right)^B\right]
+\left(\frac{fr}{2}\right)^2
}
-\frac{fr}{2}
\right],
\qquad r>0.
```

Pressure deficit and air density enter this form through $B$.

At $r=R_m$, $Q=1$, so this choice of $B$ gives

```math
\frac{B\Delta p}{e\rho}=V_{\mathrm{rot},\mathrm{nat}}^2+fV_{\mathrm{rot},\mathrm{nat}}R_m,
\qquad
G_g(R_m)=
\sqrt{V_{\mathrm{rot},\mathrm{nat}}^2+fV_{\mathrm{rot},\mathrm{nat}}R_m+\left(\frac{fR_m}{2}\right)^2}
-\frac{fR_m}{2}
=V_{\mathrm{rot},\mathrm{nat}}.
```

The normalisation therefore sets the gradient wind speed at the supplied
$R_m$ to $V_{\mathrm{rot},\mathrm{nat}}$ at every latitude. When $f=0$,
$R_m$ is also the exact radius of maximum wind. With nonzero $f$, the maximum
can lie inside $R_m$;
identifying $R_m$ with the exact maximum-wind radius uses the cyclostrophic
approximation.

The Holland kernel clips negative radial profile speeds to zero. The point
evaluator sets rotation to zero at $r=0$, avoiding evaluation of the singular
radius expression. A direct call to `holland_1980(...)` takes gradient-level
$V_{\mathrm{rot},\mathrm{nat}}$ and returns gradient-level speeds; it performs
no surface conversion or advection addition.

### 4.3 Environmental pressure

An observation's supplied non-missing `environmental_pressure_hpa` is used when
present. Otherwise [env_pressure.py](../src/malkus/wind/env_pressure.py) supplies
the following basin constants:

| Basin ID | $p_e$, hPa |
|---|---:|
| NI | 1006.5 |
| SA | 1014.1 |
| NA | 1014.1 |
| EP | 1008.8 |
| SI | 1010.6 |
| SP | 1008.1 |
| WP | 1008.3 |

The evaluator requires $p_e>p_c$. It does not infer a separate environmental
pressure field around the cyclone.

## 5. Roughness-dependent surface conversion

### 5.1 Roughness field

The GlobCover raster is mapped from land-cover classes $c_j$ to prescribed
roughness lengths $z_{0,j}$. The mapping is supplied as a CSV, rather than fitted
by the wind model. Roughness values are then averaged onto the target grid with
raster-overlap weights:

```math
\overline{z_0}(\mathbf{x})
=
\frac{\sum_j w_j(\mathbf{x})z_{0,j}}
     {\sum_j w_j(\mathbf{x})}.
```

The weights represent valid contributing raster coverage. Raster nodata values
are excluded, unknown land-cover classes are rejected, and every output cell
must have a finite roughness value. The current adapter requires an EPSG:4326
land-cover raster.

The code averages **roughness lengths before computing the scale factor**.
Because the scaling is nonlinear, this generally differs from averaging
class-specific scale factors.

### 5.2 Implemented power law

For surface height $z_s$ and gradient-reference height $z_g$, define

```math
z_\ast=\sqrt{z_sz_g},
\qquad
\gamma(\mathbf{x})
=
\left[
\ln\left(\frac{z_\ast}{\overline{z_0}(\mathbf{x})}\right)
\right]^{-1}.
```

The gradient-to-surface factor implemented by `power_law_scale_factors` is

```math
D_{\mathrm{rough}}(\mathbf{x})
=
\left(\frac{z_s}{z_g}\right)^{\gamma(\mathbf{x})}.
```

This is the power-law approximation used by
[roughness.py](../src/malkus/wind/downscale/roughness.py), whose docstring
attributes it to Wieringa. Its exponent can be interpreted as the logarithmic
slope of a neutral log profile, evaluated at the geometric-mean height:

```math
U(z)\propto\ln(z/z_0)
\quad\Longrightarrow\quad
\frac{\mathrm{d}\ln U}{\mathrm{d}\ln z}
=
\frac{1}{\ln(z/z_0)}.
```

That interpretation is a mathematical explanation of the implemented
approximation. The code does not solve a full two-layer roughness-adjustment
model such as the one discussed by
[Wieringa (1986)](https://rmets.onlinelibrary.wiley.com/doi/10.1002/qj.49711247316).

The surface height defaults to $z_s=10\ \mathrm{m}$. The gradient-reference
height default is declared once as `DEFAULT_GRADIENT_HEIGHT_M` in
[levels.py](../src/malkus/wind/levels.py). The power-law helper,
`surface_roughness_factors`, `SurfaceRoughness` and the wind-generation command
line all use this shared value. Shell runners inherit it unless
`--gradient-height-m` or the bulk runner's `GRADIENT_HEIGHT_M` environment
variable supplies an override.

The gradient-reference height is an effective model parameter; it does not
prescribe a physical boundary-layer depth.

For $z_g>z_s>\overline{z_0}>0$, the factor lies between zero and one. The
implementation validates positive finite heights and roughness and finite
non-negative output factors, but does not clip factors to one or enforce all
of these physical ordering conditions.

### 5.3 Which scale factor is applied

The surface factor multiplies the total vector after rotational and background
winds have been expressed at the profile's native level:

```math
D(\mathbf{x})=
\begin{cases}
D_{\mathrm{rough}}(\mathbf{x}),&
\text{gradient profile with roughness downscaling},\\
1/s_{\mathrm{sg}},&
\text{gradient profile without explicit downscaling},\\
1,&\text{surface-native profile}.
\end{cases}
```

Custom grid-aligned downscalers can supply $D$ instead of `SurfaceRoughness`.
Explicit downscaling replaces the uniform $1/s_{\mathrm{sg}}$ fallback; the two
factors are not multiplied together. Surface-native profiles reject an explicit
gradient-to-surface downscaler.

## 6. Geometry, taper and surface vector assembly

### 6.1 Distance and local direction

Grid-point winds use a spherical Earth of radius

```math
R_E=6\,371\,000\ \mathrm{m}.
```

This differs from the WGS84 ellipsoid used to derive track motion. Let
$(\lambda,\phi)$ be a grid point and define
$\Delta\lambda=\lambda_c-\lambda$, $\Delta\phi=\phi_c-\phi$. The spherical
distance is

```math
a=
\sin^2\left(\frac{\Delta\phi}{2}\right)
+\cos\phi\cos\phi_c
 \sin^2\left(\frac{\Delta\lambda}{2}\right),
\qquad
r=2R_E\arcsin\sqrt{a}.
```

The implemented local bearing is **from the evaluation point toward the eye**:

```math
\vartheta=
\mathrm{atan2}\left(
\sin\Delta\lambda\cos\phi_c,\;
\cos\phi\sin\phi_c-\sin\phi\cos\phi_c\cos\Delta\lambda
\right).
```

With

```math
\theta=\vartheta+h\frac{\pi}{2},
\qquad
\widehat{\mathbf{t}}=
\begin{pmatrix}
\sin\theta\\
\cos\theta
\end{pmatrix},
```

the vortex circulation is cyclonic in each hemisphere. It is purely tangential:
the model adds no boundary-layer radial inflow angle. The background rotation
$\delta_a$ is a separate adjustment to the background vector.

### 6.2 Background taper and evaluation cutoff

Only the background vector is smoothly tapered with radius. For
$r_{\mathrm{km}}=r/(1000\ \mathrm{m})$,
[decay.py](../src/malkus/wind/decay.py) evaluates

```math
d(r)
=
\frac12\left[
1+\tanh\left\{
0.004\left(500-r_{\mathrm{km}}\right)
\right\}
\right].
```

The midpoint is 500 km and the slope parameter is $0.004\ \mathrm{km^{-1}}$.
In particular, $d(0)\simeq0.982$, $d(500\ \mathrm{km})=0.5$, and
$d(1000\ \mathrm{km})\simeq0.018$. The taper is not exactly one at the eye and
does not become exactly zero at 1000 km.

The grid-field generator separately imposes a hard evaluation radius
$R_{\mathrm{eval}}$, defaulting to $1000\ \mathrm{km}$. Outside this radius,
both vector components are stored as zero. Inside it, the rotational profile
has no additional radial taper. Direct `evaluate_at_points` calls do not impose
this grid-generator cutoff.

### 6.3 Final wind equation

The background vector at the profile's native level is

```math
\mathbf{a}_{\mathrm{nat}}(t)=\begin{cases}
s_{\mathrm{sg}}\mathbf{a}_s(t),&\text{gradient-native profile},\\
\mathbf{a}_s(t),&\text{surface-native profile}.
\end{cases}
```

For Holland (1980), $\mathbf{a}_{\mathrm{nat}}=\mathbf{a}_g$.
Its eastward and northward components are written $a_{\mathrm{nat},u}$ and
$a_{\mathrm{nat},v}$ below.

The final saved surface vector at each timestep is

```math
\boxed{
\mathbf{U}_s(\mathbf{x},t)
=
\mathbf{1}_{\{r\leq R_{\mathrm{eval}}\}}
D(\mathbf{x})
\left[
G(r,t)\widehat{\mathbf{t}}(\mathbf{x},t)
+
d(r)\mathbf{a}_{\mathrm{nat}}(t)
\right].
}
```

Equivalently,

```math
u_s=D\left[G\sin\theta+d(r)a_{\mathrm{nat},u}\right],
\qquad
v_s=D\left[G\cos\theta+d(r)a_{\mathrm{nat},v}\right]
```

within the evaluation radius, with zero components outside it. The surface
speed is

```math
W_s(\mathbf{x},t)=\sqrt{u_s^2+v_s^2}.
```

For Holland (1980), this gives

```math
\mathbf{U}_s
=\mathbf{1}_{\{r\leq R_{\mathrm{eval}}\}}D
\left[G_g\widehat{\mathbf{t}}+s_{\mathrm{sg}}d\mathbf{a}_s\right].
```

Thus the local roughness factor acts on both the vortex and background flow.
With the uniform factor $D=1/s_{\mathrm{sg}}$, the background contribution is
$d\mathbf{a}_s$ and the rotational contribution is
$(G_g/s_{\mathrm{sg}})\widehat{\mathbf{t}}$.
For a fixed station and track, changing the gradient-reference height changes
the common factor $D$; the resulting vector time series are scalar multiples
of one another.
See [evaluate.py](../src/malkus/wind/evaluate.py).

## 7. Timesteps and footprints

[fields.py](../src/malkus/hazard/fields.py) implements `compute_winds`, which
returns maximum-speed event footprints in a `WindFootprintSet`. The calculation
streams surface vectors and updates each event's running maximum in the same
pass. Optional `timestep_output` also saves `u_east_ms` and `v_north_ms` as
float32 surface vectors in a disk-backed `WindFieldSet`, with a separate UTC
time axis for each event. Grid points represent cell centres; winds are not
averaged over each cell.

Persisted Zarr output uses a separate group per event and can be written one
timestep at a time. If wind evaluation raises an exception or produces
non-finite stored vectors, the entire affected slice is replaced by
$u_s(\mathbf{x},t)=v_s(\mathbf{x},t)=0$. A warning records the event ID, timestamp
and error. Later timesteps and events continue, including when every wind
evaluation in an event fails. These zero-filled slices enter footprint and
return-period calculations in the same way as other saved samples.

An event is marked complete after its requested outputs have been written,
including any zero-filled slices substituted for failed evaluations.
Incomplete events cannot be reduced to footprints. Resuming a store checks its
calculation provenance, including the level conversion, interpolation settings
and downscaling factors. Completed vectors can supply missing footprints through
`compute_footprints` or `compute_winds(..., resume=True)` without reevaluation.

For event $e$, the running maximum is

```math
\boxed{
F_e(\mathbf{x})
=
\max_{k\in e}
\sqrt{
u_s(\mathbf{x},t_k)^2+
v_s(\mathbf{x},t_k)^2
}.
}
```

The magnitude is formed at each timestep before taking the maximum. Maxima of
the individual vector components generally occur at different times and cannot
be combined to obtain this footprint. Adaptive sampling requires no duration
weights for this maximum, although peak estimates depend on sampling resolution.

## 8. Return-period maps and pooling

### 8.1 Annual maxima and empirical return periods

At each cell, events are grouped using their supplied catalogue `year`:

```math
M_y(\mathbf{x})=\max_{e:\,\mathrm{year}(e)=y}F_e(\mathbf{x}).
```

Let $N$ be the number of distinct years represented by the supplied events.
Sort annual maxima into descending order,

```math
M_{[1]}(\mathbf{x})\geq\cdots\geq M_{[N]}(\mathbf{x}).
```

The implemented plotting position is

```math
T_j=\frac{N+1}{j},
\qquad j=1,\ldots,N.
```

For a requested $T$ between adjacent empirical return periods
$T_{j+1}\leq T\leq T_j$, the map value is linearly interpolated **in return
period**, rather than in log return period or exceedance probability:

```math
W_T
=
M_{[j+1]}
+
\frac{T-T_{j+1}}{T_j-T_{j+1}}
\left(M_{[j]}-M_{[j+1]}\right).
```

Requests outside the empirical interval use the nearest endpoint value.
In particular, return periods above $N+1$ years return the largest annual
maximum; there is no fitted extreme-value tail or extrapolation.

Only represented years contribute to $N$. Missing years, including years
without retained storms after track filtering, are not automatically inserted
as zero-wind years. The caller must account for this when interpreting catalogue
exposure and return periods.
See [rp_map.py](../src/malkus/hazard/rp_map.py).

### 8.2 Combining maps

Compatible return-period maps can be pooled with non-negative weights $w_m$.
At a given location and return period the reported mean is

```math
\overline{W}_T(\mathbf{x})
=
\frac{\sum_m w_m W_{T,m}(\mathbf{x})}{\sum_m w_m}.
```

Missing member values are excluded and weights are renormalized over available
values at that cell. The reported interquartile range is

```math
\mathrm{IQR}_T(\mathbf{x})
=
Q_{0.75,w}\{W_{T,m}(\mathbf{x})\}
-
Q_{0.25,w}\{W_{T,m}(\mathbf{x})\},
```

using xarray's weighted-quantile estimator. Default weights are equal across
input maps. Members must share the grid, return periods and declared wind level.
A mean across return-period maps is an ensemble summary of those maps, not the
return-period curve of a merged event catalogue.

## 9. Assumptions and current limitations

- The vortex is axisymmetric at each timestep and responds instantaneously to
  interpolated track parameters. The model adds asymmetry through background
  advection and spatial roughness.
- Temperature and the timestep air density are spatially constant within each
  radial profile.
- Surface roughness is static and local. There is no resolved upstream fetch,
  internal boundary-layer adjustment, stability correction, displacement height,
  or wind-dependent sea-surface roughness.
- There is no separate orographic speed-up, terrain-induced turning, radial
  boundary-layer inflow, or explicit post-landfall intensity-decay model.
  Intensity changes prescribed in the input track are retained.
- Output speeds inherit the input catalogue's averaging-time convention.
  Conversion to gusts or between sustained-wind averaging periods is not
  implemented.
- $s_{\mathrm{sg}}=1/0.85$ is the default configurable surface-to-gradient
  multiplier; it is not itself a
  calibrated height or a land-cover-dependent reduction. The gradient-reference
  height is a separate effective parameter of the roughness downscaling.
- Temporal and spatial sampling, grid resolution, the evaluation cutoff and the
  empirical handling of missing years affect the resulting hazard estimates.

## 10. References

- Holland, G. J. (1980).
  [An Analytic Model of the Wind and Pressure Profiles in Hurricanes](https://journals.ametsoc.org/abstract/journals/mwre/108/8/1520-0493_1980_108_1212_aamotw_2_0_co_2.xml).
  *Monthly Weather Review*, 108, 1212–1218.
- Lin, N., and D. Chavas (2012).
  [On hurricane parametric wind and applications in storm surge modeling](https://agupubs.onlinelibrary.wiley.com/doi/full/10.1029/2011JD017126).
  *Journal of Geophysical Research: Atmospheres*, 117, D09120.
- Wieringa, J. (1986).
  [Roughness-dependent geographical interpolation of surface wind speed averages](https://rmets.onlinelibrary.wiley.com/doi/10.1002/qj.49711247316).
  *Quarterly Journal of the Royal Meteorological Society*, 112, 867–889.
  This is background on roughness adjustment; the exact implemented power law
  is given in Section 5.2 and linked to its source code.


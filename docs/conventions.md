# Conventions

`kspace` makes a few specific choices about Fourier conventions and grid
layout that matter if you're combining its output with your own FFT code,
or extending the package itself.

## The $2\pi$ wavenumber convention

Wavenumbers are defined as $k = 2\pi f$, where $f$ is the ordinary
(cycles-per-unit-length) frequency from `numpy`/`scipy`'s `fftfreq`. This is
the convention used throughout physics for spatial power spectra. Concretely:

```python
k = 2 * np.pi * np.fft.fftfreq(n, d=delta)
```

and correspondingly `dk = 2π / width` for the spacing between discrete
wavenumbers in a box of a given `width`. If you generate your own arrays to
feed into {class}`~kspace.FourierAnalysis` methods, make sure they use
this same convention — mixing $k$ and $f$ conventions will silently give
wrong amplitudes and mode locations.

## Normal vs. modified wavenumbers

Most of `kspace` — power spectra, `fftn`/`ifftn`, GRF generation — works
with the "normal" wavenumbers described above: the exact FFT frequencies
scaled by $2\pi$, with no dependence on how a derivative might be
discretized.

A few methods that compute spatial derivatives spectrally (divergence,
curl, vector potentials — see
{meth}`~kspace.FourierAnalysis.generate_waves` and the `diff_type`
argument below) instead offer **modified** wavenumbers: $k$ values altered
so that multiplying by $ik$ in Fourier space reproduces a specific
real-space finite-difference stencil exactly, rather than the exact
spectral derivative. `kspace` calls this choice `diff_type`:

- `"continuum"`: the normal, unmodified FFT wavenumbers — an exact
  spectral derivative.
- `"central"`: wavenumbers rescaled to $\sin(k\,dx)/dx$, matching a
  periodic central-difference stencil.
- `"forward"`: wavenumbers rescaled to a (complex-valued) periodic
  forward-difference stencil.

Modified wavenumbers exist so that a spectral derivative can be made to
agree with a real-space finite-difference calculation done elsewhere in a
pipeline (e.g. on a simulation grid); reach for `"continuum"` unless you
specifically need that agreement. See
[Vector potentials and curl inversion](#vector-potentials-and-curl-inversion)
below for the full set of caveats
 — in particular, `"forward"` wavenumbers
are complex and change which dot product (`k·k` vs. `k·k̄`) is correct in
downstream formulas.

## FFT normalization

{meth}`FourierAnalysis.fftn() <kspace.FourierAnalysis.fftn>` and
{meth}`~kspace.FourierAnalysis.ifftn` don't use `scipy.fft`'s default
normalization. They multiply/divide by the cell volume `dV` so that the
discrete transform approximates a continuum Fourier transform:

$$
\hat{f}(\mathbf{k}) \approx \sum_n f(\mathbf{x}_n)\, e^{-i\mathbf{k}\cdot\mathbf{x}_n} \, dV
$$

Don't mix raw `scipy.fft` calls with these wrapped methods on the same
data — the amplitudes won't match.

## `FFTArray`

{class}`~kspace.fourier_analysis.FFTArray` is a thin `ndarray` subclass
that carries the grid spacing (`delta`) as metadata, produced by
`fftn`/`make_powerspec`/etc. Some `FourierAnalysis` methods (`ifftn`,
`integrate_kspace`) require an `FFTArray` specifically and will raise
`TypeError` on a plain array, so that operations aren't silently applied to
data on an incompatible grid.

(power-energy-and-amplitude-spectra)=
## Power, energy, and amplitude spectra

A {class}`~kspace.PowerSpectrum` (`PowerLaw`, `PowerLawBetaModel`,
`DoublePowerLaw`) parametrizes the isotropic power spectrum $P(k)$
directly: calling `power_spec(k)` evaluates $P(k)$. Two related spectra are
also available, and both depend on `ndim` ($d$) because they involve
integrating $P(k)$ over the surface of a $k$-space sphere of radius $k$:

- {meth}`~kspace.PowerSpectrum.E` — the **energy spectrum**, $P(k)$
  integrated over that shell, so that $\int E(k)\,dk$ over some range of
  $k$ gives the variance contributed by that range of scales:

  $$
  E(k) = \frac{1}{(2\pi)^d} \times
  \begin{cases}
    P(k) & d = 1 \\
    2\pi k\, P(k) & d = 2 \\
    4\pi k^2\, P(k) & d = 3
  \end{cases}
  $$

  The $2\pi k$ and $4\pi k^2$ factors are the circumference/surface area of
  the shell (in 1D the "shell" is just the two points $\pm k$, so there's no
  extra geometric factor). {meth}`~kspace.PowerSpectrum.renormalize`
  uses this: it rescales $P(k)$'s normalization so that
  $\int E(k)\,dk = f_{\rm rms}^2$ over the requested range.
- {meth}`~kspace.PowerSpectrum.A` — the **amplitude spectrum**,
  $A(k) = \sqrt{E(k)\,k}$, the Fourier amplitude associated with
  wavenumber $k$.

$P(k)$ — not $E(k)$ or $A(k)$ — is the quantity that
{meth}`~kspace.FourierAnalysis.make_binned_powerspec` recovers from a
field realization; see the next section.

(gridded-vs-binned-power-spectra)=
## Gridded vs. binned power spectra

{meth}`~kspace.FourierAnalysis.make_powerspec` and
{meth}`~kspace.FourierAnalysis.make_binned_powerspec` both compute a
power spectrum from a field, but at different levels of reduction:

- `make_powerspec(data)` returns
  $P(\mathbf{k}) = |\hat{f}(\mathbf{k})|^2 / V$ on the full Fourier grid —
  one value per discrete mode $\mathbf{k}$, as an `FFTArray` of the same
  shape as the (transformed) input. It makes no isotropy assumption, so
  it's the right starting point if you need per-mode or directional power
  rather than a single curve — {meth}`~kspace.FourierAnalysis.make_binned_powerspec`
  and {meth}`~kspace.FourierAnalysis.integrate_kspace`-based
  calculations both build on it.
- `make_binned_powerspec(data, bins)` calls `make_powerspec` internally,
  then histograms the gridded values by $|\mathbf{k}|$ into 1-D bins,
  averaging over all modes in each shell — i.e. it assumes isotropy. The
  result is directly comparable to `power_spec(k)` on a `PowerSpectrum`
  instance (see
  [Power, energy, and amplitude spectra](#power-energy-and-amplitude-spectra)
  above), which is exactly $P(k)$, not $E(k)$ or $A(k)$ — as in the
  {doc}`quickstart` power-spectrum-recovery example. Bins with no grid
  modes in range come back masked (`numpy.ma.masked_invalid`) rather than
  as `0` or `NaN`.

## Divergence-free vector fields

`generate_vector_field_realization(divergence_free=True)` projects out the
longitudinal (along-$\mathbf{k}$) component of each Fourier mode:

$$
\mathbf{B}(\mathbf{k}) \mathrel{-}= \hat{\mathbf{k}}\,(\hat{\mathbf{k}} \cdot \mathbf{B}(\mathbf{k}))
$$

then rescales the result by $\sqrt{n/(n-1)}$ ($n$ = 2 or 3 dimensions) to
restore the per-component power lost by the projection, so the transverse
field still has the same power spectrum $P(k)$ as an unprojected component.

(vector-potentials-and-curl-inversion)=
(fixed-scale-filtering)=
## Fixed-scale filtering

{class}`~kspace.GaussianFilter` and {class}`~kspace.TopHatFilter` implement
the fixed-scale filtering framework of
[Perrone et al. 2026](https://arxiv.org/abs/2601.06250) for splitting a
field into a filtered ("bulk") component and a residual ("turbulent",
fluctuating) component at a chosen physical scale $\ell$. Both subclass
{class}`~kspace.filters.KSpaceFilter`, which fixes the convention shared by
the two kernels: each is an isotropic, unit-integral real-space kernel
$W_\ell(x)$, applied to a field by multiplication of its Fourier transform
rather than a real-space convolution:

$$
\widehat{\langle f \rangle}_\ell(\mathbf{k}) = \hat{W}_\ell(k)\, \hat{f}(\mathbf{k})
$$

A filter instance is callable on an array of wavenumbers and returns
$\hat{W}_\ell(k)$, normalized so that $\hat{W}_\ell(0) = 1$ — i.e. filtering
preserves the field's mean. Because `kspace` already uses the $k = 2\pi f$
convention throughout (see above), and $\hat{W}_\ell(k)$ is defined directly
as a function of that same $k$, no extra factors are needed to multiply a
filter's output onto an {class}`~kspace.FourierAnalysis` grid — construct a
filter with the same `ndim` as the `FourierAnalysis` instance and pass it to
{meth}`~kspace.FourierAnalysis.apply_filter` or
{meth}`~kspace.FourierAnalysis.decompose_filtered`:

```python
from kspace import FourierAnalysis, GaussianFilter

fa = FourierAnalysis(width, ddims)
filt = GaussianFilter(length=50.0, ndim=3)  # filter scale in the same units as width

filtered = fa.apply_filter(field, filt)  # <f>_ell, the "bulk" component
filtered, residual = fa.decompose_filtered(field, filt)  # <f>_ell and f - <f>_ell
```

`apply_filter`/`decompose_filtered` raise `ValueError` if the filter's
`ndim` doesn't match the `FourierAnalysis` instance's, since the two kernels
are not interchangeable across dimensions.

Two kernel shapes are provided, matching Perrone et al. 2026's Eqs. 4-5 and
41-42:

- {class}`~kspace.GaussianFilter`: $\hat{W}_\ell(k) = \exp(-k^2\ell^2/2)$.
- {class}`~kspace.TopHatFilter`: a spherical (ball-of-radius-$\ell$) top
  hat. `kspace` implements this with the general $n$-dimensional Bessel
  form $\hat{W}_\ell(k) = \Gamma(n/2+1)\,(2/k\ell)^{n/2}\,J_{n/2}(k\ell)$,
  which reduces to the paper's 3D expression
  $\hat{W}_\ell(k) = 3\,j_1(k\ell)/(k\ell)$ (in terms of the spherical
  Bessel function $j_1$) and generalizes it to 1D ($\mathrm{sinc}$) and 2D
  ($J_1$) fields.

(guided-filtering)=
## Edge-aware (guided) filtering

Fixed-scale filtering is linear, so it averages across any discontinuity in
the field. For the velocity field of a sloshing galaxy cluster this is a
problem: the shear across a cold front is part of the large-scale sloshing
flow, but a Gaussian or top-hat filter smears it out, and the residual then
contains a spurious dipole-like feature tracing every front.

Passing a `guide` field and `sigma_guide` to
{meth}`~kspace.FourierAnalysis.apply_filter` or
{meth}`~kspace.FourierAnalysis.decompose_filtered` turns them into a joint
(cross) bilateral filter: cells are only averaged together if they have
similar values of a *guide* field $g$,

$$
\langle f \rangle_{\ell,g}(\mathbf{x}) =
\frac{\sum_\mathbf{y} W_\ell(\mathbf{x}-\mathbf{y})\,
      G\big(g(\mathbf{x})-g(\mathbf{y})\big)\, w(\mathbf{y})\, f(\mathbf{y})}
     {\sum_\mathbf{y} W_\ell(\mathbf{x}-\mathbf{y})\,
      G\big(g(\mathbf{x})-g(\mathbf{y})\big)\, w(\mathbf{y})}
$$

where $W_\ell$ is any of the fixed-scale kernels above, $G$ is a Gaussian of
width `sigma_guide`, and $w$ are optional extra weights (e.g. the density,
for mass-weighted filtering). Cold fronts are contact discontinuities, across
which the entropy jumps while the pressure is continuous, so the natural
guide is $g = \ln K$ with $K = T\rho^{-2/3}$: cells on opposite sides of a
front get negligible mutual weight, and the velocity jump stays in the
filtered component. As `sigma_guide` $\to \infty$ the filter reduces to
the plain (unguided) fixed-scale filter.

The sum is computed with the piecewise-linear bilateral approximation
(Durand & Dorsey 2002): the guide is sampled at levels spaced by
`level_spacing * sigma_guide`, each level is an ordinary FFT convolution with
$W_\ell$, and the result is interpolated linearly in $g(\mathbf{x})$. The
cost is one FFT filter per level and component, and the error relative to
the exact sum scales as `level_spacing**2` (the default of 0.5 is accurate
to well under 1% of a jump). Because the guided filter is nonlinear it is
evaluated in real space, but like the plain filter it accepts real- or
Fourier-space input and honors `return_fft`. Simulation sub-volumes are
usually not periodic: pass `periodic=False` to zero-pad the data so the
kernel is truncated and renormalized at the box edges rather than wrapping
around. `periodic=False` and mass-weighting (`weights`) also work without a
guide, giving an ordinary linear filter on non-periodic or weighted data.

**Smoothing the guide.** Unlike a linear filter, whose residual
$(1 - \hat{W}_\ell)\hat{f}$ can never have more power than $\hat{f}$ at any
$k$, the guided filter's output changes wherever the guide does. If the guide
jumps more sharply than the data — in simulations the entropy jump at a cold
front is often resolved over fewer cells than the velocity shear — the
filtered field is sharper than the data, and the residual gains spurious
power near the grid scale, possibly exceeding that of the unfiltered field.
`guide_smoothing` smooths the guide with a Gaussian of the given width (in
the units of the grid) before filtering; setting it to about the width of the
jumps in the data (typically 1–2 cells) removes the artifact. Comparing the
residual's power spectrum with that of the unfiltered field is a quick check.

**Choosing `sigma_guide`.** It must be well below the jump in $\ln K$ across
the fronts you want to preserve (look at a profile across one), but above the
scatter in $\ln K$ within a sloshing layer. Too small, and the filter averages
over few cells — the smooth background entropy gradient also suppresses
averaging in the radial direction — so some turbulence stays in the bulk
component. Too large, and it averages across fronts again. Run a few values
and look for a plateau in the residual near the fronts;
{meth}`~kspace.FourierAnalysis.discontinuity_mask` with `kind="contact"`
flags front cells (large $|\nabla \ln K|$ with a much smaller
$|\nabla \ln P|$, which excludes shocks) for this check, and for excluding
the fronts themselves from turbulence statistics. With `kind="shock"` it
instead flags shocks: a large $|\nabla \ln P|$ with a smaller
$|\nabla \ln K|$ (the density always increases across a shock), in
compressing gas ($\nabla \cdot \mathbf{v} < 0$, which rules out steep but
smooth pressure gradients such as in a cluster core). With `kind="both"` it
flags either. The velocity field is a required argument. Mixing layers at fronts (e.g. Kelvin–Helmholtz rolls)
have intermediate entropy and are partly treated as their own layer, so
turbulence measured right at a front is best regarded as a lower bound.

## Vector potentials and curl inversion

Given a divergence-free vector field $\mathbf{B}$,
{meth}`~kspace.FourierAnalysis.potential_of_field` recovers a vector
potential $\mathbf{A}$ with $\mathbf{B} = \nabla \times \mathbf{A}$ in the
Coulomb gauge ($\nabla \cdot \mathbf{A} = 0$), using

$$
\hat{\mathbf{A}}(\mathbf{k}) = \frac{i\,\mathbf{k} \times \hat{\mathbf{B}}(\mathbf{k})}{\mathbf{k}\cdot\mathbf{k}}
$$

In 2D, $\mathbf{k}$ and $\hat{\mathbf{B}}$ are both 2-vectors, so their cross
product collapses to a scalar — $\mathbf{A}$ is just that out-of-plane
component.

This inversion, and the corresponding {meth}`~kspace.FourierAnalysis.curl_of_field`
/ {meth}`~kspace.FourierAnalysis.divergence_component`, accept a
`diff_type` argument selecting which wavenumbers to use in the underlying
formula (see {meth}`~kspace.FourierAnalysis.generate_waves`):

- `"continuum"` (default): the exact FFT wavenumbers. This is the exact
  algebraic inverse of a curl computed the same way — *not* of
  {meth}`~kspace.FourierAnalysis.curl_of_field`, which differentiates in
  real space via `numpy.gradient` and only agrees with the spectral result
  at low $k$.
- `"central"`: wavenumbers modified to match a real-space central-difference
  stencil ($\sin(k\,dx)/dx$). These remain real-valued, so the formulas above
  apply unchanged.
- `"forward"`: wavenumbers modified to match a forward-difference stencil.
  These are *complex*-valued, and the $\mathbf{k}\cdot\mathbf{k}$ above is
  the plain (unconjugated) self-dot-product $\sum k_i^2$ — not
  $\sum |k_i|^2$ — since that's what the underlying vector identity
  $\mathbf{k}\times(\mathbf{k}\times\mathbf{B}) = \mathbf{k}(\mathbf{k}\cdot\mathbf{B}) - (\mathbf{k}\cdot\mathbf{k})\mathbf{B}$
  requires. The two coincide for the real-valued `"continuum"`/`"central"`
  cases but not for `"forward"`.

"""
Edge-aware ("guided") filtering of fields at a fixed scale.

A linear filter such as :class:`~kspace.GaussianFilter` averages across any
discontinuity in the field, so a sharp jump -- e.g. the velocity shear across
a cold front in a sloshing galaxy cluster -- is smeared into the filtered
("bulk") component and leaves a spurious, dipole-like feature in the residual
("turbulent") component. The joint (cross) bilateral filter implemented here
avoids this by only averaging together cells with similar values of a
*guide* field g (for cold fronts, the log of the gas entropy):

.. math::
    \\langle f \\rangle_{\\ell,g}(\\mathbf{x}) =
    \\frac{\\sum_\\mathbf{y} W_\\ell(\\mathbf{x}-\\mathbf{y})\\,
           G(g(\\mathbf{x})-g(\\mathbf{y}))\\, w(\\mathbf{y})\\, f(\\mathbf{y})}
          {\\sum_\\mathbf{y} W_\\ell(\\mathbf{x}-\\mathbf{y})\\,
           G(g(\\mathbf{x})-g(\\mathbf{y}))\\, w(\\mathbf{y})}

where :math:`W_\\ell` is any :class:`~kspace.filters.KSpaceFilter`, G is a
Gaussian of width ``sigma_guide`` and w are optional extra weights (e.g. the
density, for mass-weighted / Favre filtering).

The sum is evaluated with the piecewise-linear bilateral approximation
(Durand & Dorsey 2002): the guide is sampled at levels g_q spaced by
``level_spacing * sigma_guide``; for each level the numerator and denominator
are ordinary convolutions with :math:`W_\\ell` (done by FFT, exactly as in
:meth:`~kspace.FourierAnalysis.apply_filter`), and the result is linearly
interpolated in g(x) between levels. The cost is O(Q N log N) for Q levels,
and the error relative to the exact sum scales as ``level_spacing**2``.

Most users should call this through
:meth:`~kspace.FourierAnalysis.apply_filter` and
:meth:`~kspace.FourierAnalysis.decompose_filtered` with the ``guide`` and
``sigma_guide`` arguments.
"""

import numpy as np
from scipy import ndimage
from scipy.fft import fftfreq as _fftfreq
from scipy.fft import irfftn, next_fast_len, rfftfreq, rfftn


def _kmag_rfft(shape, delta):
    """|k| on the rfftn grid of a real array of the given shape, using the
    k = 2*pi*f convention."""
    kvec = [
        2.0 * np.pi * _fftfreq(n, d=d)
        for n, d in zip(shape[:-1], delta[:-1], strict=True)
    ]
    kvec.append(2.0 * np.pi * rfftfreq(shape[-1], d=delta[-1]))
    kk = np.zeros([len(k) for k in kvec])
    for i, k in enumerate(kvec):
        sl = [None] * len(kvec)
        sl[i] = slice(None)
        kk = kk + k[tuple(sl)] ** 2
    return np.sqrt(kk)


def guided_filter(
    data,
    guide,
    filt,
    sigma_guide,
    delta,
    weights=None,
    level_spacing=0.5,
    periodic=True,
    pad=None,
    workers=None,
    dtype=np.float64,
    guide_smoothing=None,
):
    """
    Joint bilateral (guide-weighted) filter of a scalar or vector field on a
    regular grid. See the module docstring for the definition.

    Parameters
    ----------
    data : ndarray
        The field to filter, of shape `ddims` (scalar) or (ncomp, \\*ddims)
        (vector).
    guide : ndarray or None
        The guide field g, of shape `ddims`. For cold fronts use the log of
        the entropy, e.g. ``np.log(T * rho**(-2/3))``; a passive scalar
        also works. None disables the guide, giving an ordinary
        (optionally weighted, optionally non-periodic) linear filter.
    filt : KSpaceFilter
        The spatial kernel :math:`W_\\ell`, e.g. ``GaussianFilter(ell)``.
    sigma_guide : float
        Width of the Gaussian range kernel G, in the units of `guide`.
        ``np.inf`` disables the guide, like ``guide=None``. Ignored if
        `guide` is None.
    delta : array-like
        Grid spacing along each dimension (same units as `filt.length`).
    weights : ndarray, optional
        Extra non-negative weights w of shape `ddims` (e.g. the density, for
        mass-weighted filtering). Default: uniform.
    level_spacing : float, optional
        Spacing of the guide levels in units of `sigma_guide`. Default 0.5;
        0.25 is essentially exact.
    periodic : boolean, optional
        If True (default), the kernel wraps around the box, as in
        :meth:`~kspace.FourierAnalysis.apply_filter`. If False, the data
        are zero-padded so the kernel is truncated at the box edges and
        renormalized (appropriate for a sub-volume cut out of a
        simulation).
    pad : int or sequence of ints, optional
        Number of padding cells per axis when `periodic` is False. Default:
        enough to cover the kernel's support (``filt.support``).
    workers : int, optional
        Number of threads for scipy.fft.
    dtype : numpy dtype, optional
        Working precision. ``np.float32`` halves memory for large grids.
    guide_smoothing : float, optional
        Gaussian width (same units as `delta`) with which to smooth the
        guide before filtering. The filtered field changes wherever the
        guide does, so if the guide jumps more sharply than the data (e.g.
        the entropy across a cold front changes over fewer cells than the
        velocity shear), the filtered field will be *sharper than the data*,
        adding spurious grid-scale power to the residual. Smoothing the
        guide by about the width of the jumps in the data (typically 1-2
        cells) avoids this. Default: no smoothing.

    Returns
    -------
    ndarray
        The filtered field, same shape as `data`.
    """
    data = np.asarray(data, dtype=dtype)
    ndim = filt.ndim
    if data.ndim not in (ndim, ndim + 1):
        raise ValueError(
            f"Filter is {ndim}-dimensional but the data are "
            f"{data.ndim}-dimensional!"
        )
    scalar = data.ndim == ndim
    if scalar:
        data = data[None]
    shape = data.shape[1:]
    if guide is None:
        sigma_guide = np.inf
    else:
        guide = np.asarray(guide, dtype=dtype)
        if guide.shape != shape:
            raise ValueError("The guide field must have the same shape as the data!")
        if sigma_guide <= 0.0 or level_spacing <= 0.0:
            raise ValueError("sigma_guide and level_spacing must be positive!")
        if not np.all(np.isfinite(guide)):
            raise ValueError("The guide field must be finite everywhere!")
    if weights is not None:
        weights = np.asarray(weights, dtype=dtype)
        if weights.shape != shape:
            raise ValueError("The weights must have the same shape as the data!")
        if np.any(weights < 0):
            raise ValueError("The weights must be non-negative!")
    delta = np.broadcast_to(np.asarray(delta, dtype=float), (ndim,))
    if guide_smoothing and not np.isinf(sigma_guide):
        if guide_smoothing < 0.0:
            raise ValueError("guide_smoothing must be non-negative!")
        guide = ndimage.gaussian_filter(
            guide, guide_smoothing / delta, mode="wrap" if periodic else "nearest"
        )

    # FFT grid: the data grid itself (periodic), or a zero-padded one
    if periodic:
        fshape = shape
    else:
        if pad is None:
            pad = np.ceil(filt.support / delta).astype(int)
        pad = np.broadcast_to(np.asarray(pad, dtype=int), (ndim,))
        fshape = tuple(
            next_fast_len(int(n + p)) for n, p in zip(shape, pad, strict=True)
        )
    inner = tuple(slice(0, n) for n in shape)
    w_hat = filt(_kmag_rfft(fshape, delta)).astype(dtype)

    def convolve(a):
        return irfftn(
            rfftn(a, s=fshape, workers=workers) * w_hat, s=fshape, workers=workers
        )[inner]

    if np.isinf(sigma_guide):
        # No guide: an ordinary (optionally weighted) normalized convolution
        g = np.ones(shape, dtype=dtype) if weights is None else weights
        den = convolve(g)
        out = np.stack([convolve(g * c) for c in data]) / den
        return out[0] if scalar else out

    dg = level_spacing * sigma_guide
    gmin, gmax = float(guide.min()), float(guide.max())
    levels = gmin + dg * np.arange(int(np.floor((gmax - gmin) / dg)) + 2)
    # Only levels that some cell interpolates from (|g - g_q| < dg) are needed
    counts = np.histogram(guide, bins=np.append(levels, levels[-1] + dg))[0]
    needed = (counts > 0) | (np.concatenate([[0], counts[:-1]]) > 0)
    levels = levels[needed]

    out = np.zeros_like(data)
    for gq in levels:
        hat = 1.0 - np.abs(guide - gq) / dg
        sel = hat > 0.0
        if not sel.any():
            continue
        g = np.exp(-0.5 * ((guide - gq) / sigma_guide) ** 2)
        if weights is not None:
            g *= weights
        den = convolve(g)[sel]
        # Cells contributing to this level carry weight >= exp(-level_spacing**2/2)
        # at their own position, so den is only ~0 where the weights vanish.
        good = np.abs(den) > np.finfo(dtype).tiny * 1e6
        h = hat[sel]
        for c in range(data.shape[0]):
            num = convolve(g * data[c])[sel]
            out[c][sel] += h * np.where(good, num / np.where(good, den, 1.0), 0.0)
    return out[0] if scalar else out

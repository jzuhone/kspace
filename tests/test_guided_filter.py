import numpy as np
import pytest

from kspace import FourierAnalysis, GaussianFilter, TopHatFilter


def _front_setup(n=48, ndim=3, seed=0):
    """A planar 'cold front' at x = n/2 (and x = 0 by periodicity): a jump of
    0.7 in the guide (ln K) and of 400 in the tangential velocity, plus
    small-scale noise standing in for turbulence."""
    rng = np.random.default_rng(seed)
    ddims = [n] * ndim
    fa = FourierAnalysis(np.full(ndim, float(n)), ddims)
    x = np.indices(ddims)[0]
    cold = x < n // 2
    guide = np.where(cold, 0.0, 0.7) + 0.02 * rng.standard_normal(ddims)
    turb = 30.0 * rng.standard_normal(ddims)
    v = np.where(cold, 400.0, 0.0) + turb
    return fa, guide, v, turb, x


def _bruteforce_2d(v, guide, ell, sigma_guide):
    """Exact periodic bilateral sum with a sampled Gaussian kernel."""
    num = np.zeros_like(v)
    den = np.zeros_like(v)
    r = int(np.ceil(5 * ell))
    for di in range(-r, r + 1):
        for dj in range(-r, r + 1):
            w = np.exp(-0.5 * (di * di + dj * dj) / ell**2) * np.exp(
                -0.5 * ((guide - np.roll(guide, (di, dj), (0, 1))) / sigma_guide) ** 2
            )
            num += w * np.roll(v, (di, dj), (0, 1))
            den += w
    return num / den


def test_wide_guide_kernel_reduces_to_apply_filter():
    fa, guide, v, _, _ = _front_setup(n=24)
    filt = GaussianFilter(3.0, ndim=3)
    guided = fa.apply_filter(v, filt, guide=guide, sigma_guide=1e6)
    np.testing.assert_allclose(guided, fa.apply_filter(v, filt), atol=1e-8)


def test_infinite_sigma_guide_is_linear_filter():
    fa, guide, v, _, _ = _front_setup(n=24)
    filt = GaussianFilter(3.0, ndim=3)
    out = fa.apply_filter(v, filt, guide=guide, sigma_guide=np.inf)
    np.testing.assert_allclose(out, fa.apply_filter(v, filt), atol=1e-8)
    rho = np.exp(np.random.default_rng(5).normal(size=guide.shape))
    out_w = fa.apply_filter(v, filt, guide=guide, sigma_guide=np.inf, weights=rho)
    expected = fa.apply_filter(rho * v, filt) / fa.apply_filter(rho, filt)
    np.testing.assert_allclose(out_w, expected, atol=1e-8)
    # weights without a guide give the same weighted linear filter
    np.testing.assert_allclose(
        fa.apply_filter(v, filt, weights=rho), expected, atol=1e-8
    )


def test_unguided_real_space_path_matches_kspace_path():
    # Uniform weights force the real-space (normalized convolution) path;
    # with periodic=True it must match the plain k-space product.
    fa, guide, v, _, _ = _front_setup(n=24)
    filt = GaussianFilter(3.0, ndim=3)
    out = fa.apply_filter(v, filt, weights=np.ones_like(v))
    np.testing.assert_allclose(out, fa.apply_filter(v, filt), atol=1e-8)


@pytest.mark.parametrize("use_guide", [False, True])
def test_fft_input_and_output(use_guide):
    fa, guide, v, _, _ = _front_setup(n=16)
    filt = GaussianFilter(2.0, ndim=3)
    kw = {"guide": guide, "sigma_guide": 0.2} if use_guide else {}
    real = fa.apply_filter(v, filt, **kw)
    from_fft = fa.apply_filter(fa.fftn(v), filt, **kw)
    np.testing.assert_allclose(from_fft, real, atol=1e-8)
    to_fft = fa.apply_filter(v, filt, return_fft=True, **kw)
    np.testing.assert_allclose(fa.ifftn(to_fft), real, atol=1e-8)
    f_hat, r_hat = fa.decompose_filtered(v, filt, return_fft=True, **kw)
    np.testing.assert_allclose(fa.ifftn(f_hat), real, atol=1e-8)
    np.testing.assert_allclose(fa.ifftn(f_hat) + fa.ifftn(r_hat), v, atol=1e-8)


@pytest.mark.parametrize("periodic", [True, False])
@pytest.mark.parametrize("filt_cls", [GaussianFilter, TopHatFilter])
def test_constant_field_is_preserved(periodic, filt_cls):
    fa, guide, _, _, _ = _front_setup(n=20)
    rho = np.exp(np.random.default_rng(3).normal(size=guide.shape))
    vec = np.ones((3,) + guide.shape) * np.array([1.0, -2.0, 5.0])[:, None, None, None]
    out = fa.apply_filter(
        vec,
        filt_cls(3.0, ndim=3),
        guide=guide,
        sigma_guide=0.1,
        weights=rho,
        periodic=periodic,
    )
    np.testing.assert_allclose(out, vec, rtol=1e-10, atol=1e-10)


def test_matches_bruteforce_bilateral_sum():
    rng = np.random.default_rng(1)
    n = 40
    fa = FourierAnalysis(np.array([n, n], dtype=float), [n, n])
    x = np.indices((n, n))[0]
    guide = np.where(x < n // 2, 0.0, 0.5) + 0.03 * rng.standard_normal((n, n))
    v = np.where(x < n // 2, 400.0, 0.0) + 50.0 * rng.standard_normal((n, n))
    exact = _bruteforce_2d(v, guide, 2.0, 0.1)
    fast = fa.apply_filter(
        v, GaussianFilter(2.0, ndim=2), guide=guide, sigma_guide=0.1, level_spacing=0.25
    )
    # error well under 1% of the 400 jump
    assert np.abs(fast - exact).max() < 1.0


def test_front_jump_stays_in_filtered_component():
    fa, guide, v, turb, x = _front_setup(n=48)
    filt = GaussianFilter(4.0, ndim=3)
    near = (np.abs(x - 24) <= 4) | (x <= 4) | (x >= 43)

    _, res_plain = fa.decompose_filtered(v, filt)
    _, res_guided = fa.decompose_filtered(v, filt, guide=guide, sigma_guide=0.1)

    err_plain = np.sqrt(((res_plain - turb)[near] ** 2).mean())
    err_guided = np.sqrt(((res_guided - turb)[near] ** 2).mean())
    assert err_plain > 50.0  # the smeared 400 jump leaks into the residual
    assert err_guided < 10.0
    assert err_guided < 0.1 * err_plain


def test_decompose_guided_reconstructs_field():
    fa, guide, v, _, _ = _front_setup(n=16)
    vec = np.stack([v, -v, 0.5 * v])
    filtered, residual = fa.decompose_filtered(
        vec, GaussianFilter(2.0, ndim=3), guide=guide, sigma_guide=0.2
    )
    np.testing.assert_allclose(filtered + residual, vec, atol=1e-12)


def test_nonperiodic_does_not_wrap_around():
    # A jump in v at the box edge only (no jump in the guide): with periodic
    # wrapping the two faces mix; without it they must not.
    n = 32
    fa = FourierAnalysis(np.array([n, n], dtype=float), [n, n])
    x = np.indices((n, n))[0]
    v = np.where(x < n // 2, 1.0, 0.0) * (x < 3) + np.where(x >= n - 3, 100.0, 0.0)
    guide = np.zeros((n, n))
    filt = GaussianFilter(1.5, ndim=2)
    per = fa.apply_filter(v, filt, guide=guide, sigma_guide=1.0, periodic=True)
    nonper = fa.apply_filter(v, filt, guide=guide, sigma_guide=1.0, periodic=False)
    assert per[0].mean() > 10.0
    assert nonper[0].mean() < 2.0
    # same without a guide
    assert fa.apply_filter(v, filt)[0].mean() > 10.0
    assert fa.apply_filter(v, filt, periodic=False)[0].mean() < 2.0


def test_float32_matches_float64():
    fa, guide, v, _, _ = _front_setup(n=20)
    filt = GaussianFilter(2.0, ndim=3)
    a = fa.apply_filter(v, filt, guide=guide, sigma_guide=0.1)
    b = fa.apply_filter(v, filt, guide=guide, sigma_guide=0.1, dtype=np.float32)
    assert b.dtype == np.float32
    np.testing.assert_allclose(b, a, atol=0.05)


def test_guide_smoothing_matches_presmoothed_guide():
    from scipy import ndimage

    fa, guide, v, _, _ = _front_setup(n=20)
    filt = GaussianFilter(2.0, ndim=3)
    a = fa.apply_filter(v, filt, guide=guide, sigma_guide=0.1, guide_smoothing=1.5)
    g = ndimage.gaussian_filter(guide, 1.5, mode="wrap")
    np.testing.assert_allclose(a, fa.apply_filter(v, filt, guide=g, sigma_guide=0.1))


def test_guide_smoothing_removes_spurious_residual_power():
    # The velocity jump is spread over a few cells, the guide jump over less
    # than one: the unsmoothed guided bulk is sharper than the data, so the
    # residual has more small-scale power than the field itself. Smoothing
    # the guide to the width of the velocity jump fixes this.
    n = 64
    fa = FourierAnalysis(np.array([n, n], dtype=float), [n, n])
    x = np.indices((n, n))[0].astype(float)
    # periodic signed distance to fronts at x = 0 and x = n/2
    s = n / (2.0 * np.pi) * np.sin(2.0 * np.pi * x / n)
    guide = 0.35 * np.tanh(s / 0.3)
    v = 200.0 * np.tanh(s / 2.5)
    v = v + 5.0 * np.random.default_rng(2).standard_normal((n, n))
    filt = GaussianFilter(6.0, ndim=2)
    high_k = fa.kmag > 0.5 * fa.kmag.max()

    def high_k_power(field):
        return np.sum(np.abs(fa.fftn(field))[high_k] ** 2)

    res_sharp = v - fa.apply_filter(v, filt, guide=guide, sigma_guide=0.1)
    res_smooth = v - fa.apply_filter(
        v, filt, guide=guide, sigma_guide=0.1, guide_smoothing=2.0
    )
    assert high_k_power(res_sharp) > 1.5 * high_k_power(v)
    assert high_k_power(res_smooth) < 1.05 * high_k_power(v)


def test_guided_filter_rejects_bad_input():
    fa, guide, v, _, _ = _front_setup(n=16)
    filt = GaussianFilter(2.0, ndim=3)
    with pytest.raises(ValueError):
        fa.apply_filter(v, GaussianFilter(2.0, ndim=2), guide=guide, sigma_guide=0.1)
    with pytest.raises(ValueError):
        fa.apply_filter(v, filt, guide=guide[:-1], sigma_guide=0.1)
    with pytest.raises(ValueError):
        fa.apply_filter(v, filt, guide=guide, sigma_guide=-0.1)
    with pytest.raises(ValueError):
        fa.apply_filter(v, filt, guide=guide, sigma_guide=0.1, guide_smoothing=-1.0)
    with pytest.raises(ValueError):
        fa.apply_filter(v, filt, guide=guide)
    with pytest.raises(ValueError):
        fa.apply_filter(v, filt, sigma_guide=0.1)
    with pytest.raises(ValueError):
        fa.apply_filter(v, filt, weights=-np.ones_like(v))


def _mask_setup(n=64):
    """A contact at x=20 (entropy jumps, pressure continuous) and a shock at
    x=44 (pressure and entropy both jump, pressure more), with gas flowing in
    +x and decelerating (compressing) through the shock."""
    fa = FourierAnalysis(np.array([n, n], dtype=float), [n, n])
    x = np.indices((n, n))[0]
    ln_k = 0.01 * x + np.where(x >= 20, 0.7, 0.0) + np.where(x >= 44, 0.1, 0.0)
    ln_p = -0.01 * x + np.where(x >= 44, 1.0, 0.0)
    vel = np.stack([np.where(x >= 44, 100.0, 400.0), np.zeros((n, n))])
    return fa, x, ln_k, ln_p, vel


@pytest.mark.parametrize(
    "kind, expected",
    [("contact", {19, 20}), ("shock", {43, 44}), ("both", {19, 20, 43, 44})],
)
def test_discontinuity_mask_separates_fronts_and_shocks(kind, expected):
    fa, x, ln_k, ln_p, vel = _mask_setup()
    mask = fa.discontinuity_mask(ln_k, ln_p, vel, kind=kind)
    assert set(np.unique(x[mask])) == expected


def test_discontinuity_mask_requires_compression_for_shocks():
    # the same pressure jump in an expanding flow is not a shock
    fa, x, ln_k, ln_p, vel = _mask_setup()
    assert not fa.discontinuity_mask(ln_k, ln_p, -vel, kind="shock").any()
    # contacts don't depend on the velocity
    np.testing.assert_array_equal(
        fa.discontinuity_mask(ln_k, ln_p, -vel, kind="contact"),
        fa.discontinuity_mask(ln_k, ln_p, vel, kind="contact"),
    )


def test_discontinuity_mask_ignores_ambiguous_cells_and_bad_input():
    # entropy and pressure jump by similar amounts: neither a contact
    # (pressure not continuous) nor a shock (entropy jump not smaller)
    n = 32
    fa = FourierAnalysis(np.array([n, n], dtype=float), [n, n])
    x = np.indices((n, n))[0]
    ln_k = np.where(x >= 16, 0.5, 0.0)
    ln_p = np.where(x >= 16, 0.4, 0.0)
    vel = np.stack([np.where(x >= 16, 0.0, 100.0), np.zeros((n, n))])
    assert not fa.discontinuity_mask(ln_k, ln_p, vel, kind="both").any()
    with pytest.raises(ValueError):
        fa.discontinuity_mask(ln_k, ln_p, vel, kind="cold_front")
    with pytest.raises(ValueError):
        fa.discontinuity_mask(ln_k, ln_p, vel[0])

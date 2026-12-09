"""Overlaps, mode projections and basis construction."""
import numpy as np
import pytest

from structured_optics import (
    bessel_basis, hg_basis, hg_proj, int_overlap, lg_basis, lg_proj, overlap,
)


def _hg(beam_factory, n, m, **kw):
    b = beam_factory(Dx=96, **kw); b.hg(n, m); return b


def _unit(pol_dim, k=0):
    """Unit polarization vector e_k with pol_dim components."""
    v = [0] * pol_dim
    v[k] = 1
    return v


def _reference_basis(b, N, polarization, angle=0, z=0, waist=None):
    """Ground truth: Beam.hg called mode by mode (also supports z)."""
    aux = b.copy_clean()
    if waist is not None:
        aux.waist = waist
    out = np.empty((N + 1, N + 1, b.pol, b.Dy, b.Dx), complex)
    for n in range(N + 1):
        for m in range(N + 1):
            aux.hg(n, m, z=z, angle=angle, polarization=polarization)
            out[n, m] = aux.field
    return out


def _assert_same(expected, got):
    assert got.shape == expected.shape
    np.testing.assert_allclose(got, expected, rtol=0,
                               atol=1e-10 * np.abs(expected).max())


def _gram(basis):
    flat = basis.reshape(basis.shape[0] * basis.shape[1], -1)
    g = flat.conj() @ flat.T
    d = np.diag(g).real
    return g / np.sqrt(np.outer(d, d))


# ------------------------------------------------------- overlaps / projections
def test_overlap_of_a_beam_with_itself_is_one(beam_factory):
    b = _hg(beam_factory, 1, 0)
    assert overlap(b, b) == pytest.approx(1.0)
    assert (3j * b).field.any()
    assert abs(overlap(3j * b, b)) == pytest.approx(1.0)  # normalized: amplitude does not matter


def test_overlap_is_conjugate_symmetric_and_picks_up_the_relative_phase(beam_factory):
    a, b = _hg(beam_factory, 0, 0), _hg(beam_factory, 0, 0)
    assert overlap(a * np.exp(0.7j), b) == pytest.approx(np.exp(0.7j))
    assert overlap(a, b * np.exp(0.7j)) == pytest.approx(np.exp(-0.7j))


def test_orthogonal_modes_have_zero_overlap(beam_factory):
    assert abs(overlap(_hg(beam_factory, 1, 0), _hg(beam_factory, 0, 1))) < 1e-9


def test_intensity_overlap_is_symmetric_and_phase_blind(beam_factory):
    a, b = _hg(beam_factory, 1, 0), _hg(beam_factory, 0, 0)
    assert int_overlap(a, b) == pytest.approx(int_overlap(b, a))
    assert int_overlap(a * np.exp(1.1j), b) == pytest.approx(int_overlap(a, b))
    assert int_overlap(a, b) >= 0


def test_hg_projection_recovers_a_superposition(beam_factory):
    mix = _hg(beam_factory, 1, 0) + 1j * _hg(beam_factory, 0, 2)
    n, m, ov = hg_proj(mix, 3)
    assert n.shape == m.shape == ov.shape == (4, 4)
    assert abs(ov[1, 0]) == pytest.approx(1 / np.sqrt(2), abs=1e-9)
    assert abs(ov[0, 2]) == pytest.approx(1 / np.sqrt(2), abs=1e-9)
    assert ov[0, 2] / ov[1, 0] == pytest.approx(1j)
    others = np.ones((4, 4), bool); others[1, 0] = others[0, 2] = False
    assert np.abs(ov[others]).max() < 1e-9


def test_lg_projection_finds_the_generating_mode(beam_factory):
    b = beam_factory(Dx=96); b.lg(2, 1)
    l, p, ov = lg_proj(b, 3)
    assert ov.shape == (7, 2)
    peak = np.unravel_index(np.abs(ov).argmax(), ov.shape)
    assert (l[peak], p[peak]) == (2, 1)
    assert abs(ov[peak]) == pytest.approx(1.0, abs=1e-6)


def test_projection_does_not_modify_the_beam(beam_factory):
    b = _hg(beam_factory, 1, 1); before = b.field.copy()
    hg_proj(b, 2); lg_proj(b, 2)
    assert np.array_equal(b.field, before)


# ------------------------------------------------------------------ hg_basis
@pytest.mark.parametrize("pol_dim", [1, 2, 3])
def test_hg_basis_shape_has_polarization_axis(beam_factory, pol_dim):
    b = beam_factory(pol_dim=pol_dim, Dx=48)
    assert hg_basis(b, 2, polarization=_unit(pol_dim)).shape == (3, 3, pol_dim, b.Dy, b.Dx)


@pytest.mark.parametrize("angle", [0, 0.3, np.pi / 2])
def test_hg_basis_is_orthonormal(beam_factory, angle):
    b = beam_factory(Dx=96)
    basis = hg_basis(b, 2, polarization=[1], angle=angle)
    assert np.allclose(_gram(basis), np.eye(9), atol=1e-5)


@pytest.mark.parametrize("angle", [0, 0.3, -0.7, np.pi / 2, 2 * np.pi])
@pytest.mark.parametrize("pol_dim", [1, 2, 3])
@pytest.mark.parametrize("N", [0, 1, 3])
def test_hg_basis_matches_per_mode_hg(beam_factory, angle, pol_dim, N):
    b = beam_factory(pol_dim=pol_dim, Dx=64)
    pol = _unit(pol_dim, pol_dim - 1)            # last component: H, V or Z
    _assert_same(_reference_basis(b, N, pol, angle=angle),
                 hg_basis(b, N, polarization=pol, angle=angle))


@pytest.mark.parametrize("pol", [[1, 0], [0, 1], [1, 1], [0.6, 0.8], [1, 1j]])
def test_hg_basis_general_jones_vectors(beam_factory, pol):
    b = beam_factory(pol_dim=2, Dx=64)
    _assert_same(_reference_basis(b, 2, pol, angle=0.4),
                 hg_basis(b, 2, polarization=pol, angle=0.4))


def test_hg_basis_default_polarization(beam_factory):
    b = beam_factory(pol_dim=2, Dx=64)
    _assert_same(_reference_basis(b, 2, None), hg_basis(b, 2))


def test_hg_basis_waist_override(beam_factory):
    b = beam_factory(pol_dim=2, Dx=64)
    _assert_same(_reference_basis(b, 2, [1, 0], waist=5e-4),
                 hg_basis(b, 2, polarization=[1, 0], waist=5e-4))
    assert not np.allclose(hg_basis(b, 1, waist=5e-4), hg_basis(b, 1))


@pytest.mark.parametrize("angle", [0, 0.3])
def test_hg_basis_off_center_beam(beam_factory, angle):
    b = beam_factory(pol_dim=2, Dx=64, x0=1e-4, y0=-2e-4)
    _assert_same(_reference_basis(b, 2, [1, 0], angle=angle),
                 hg_basis(b, 2, polarization=[1, 0], angle=angle))


@pytest.mark.parametrize("angle", [0, 0.3])
def test_hg_basis_propagation(beam_factory, angle):
    b = beam_factory(pol_dim=2, Dx=64)
    _assert_same(_reference_basis(b, 2, [1, 0], angle=angle, z=0.05),
                 hg_basis(b, 2, polarization=[1, 0], angle=angle, z=0.05))


def test_hg_basis_norm1_is_a_single_global_scale(beam_factory):
    b = beam_factory(Dx=64)
    raw = hg_basis(b, 2, polarization=[1])
    normed = hg_basis(b, 2, polarization=[1], norm1=True)
    assert np.abs(normed).max() == pytest.approx(1.0)
    np.testing.assert_allclose(normed, raw / np.abs(raw).max(), atol=1e-12)


def test_hg_basis_does_not_modify_the_beam(beam_factory):
    b = beam_factory(pol_dim=2, Dx=48)
    b.hg(1, 0, polarization=[1, 0])
    field, x, y = b.field.copy(), np.array(b.x), np.array(b.y)
    x0, y0 = b.x0, b.y0
    hg_basis(b, 2, polarization="all", angle=0.3)       # rotated path
    assert np.array_equal(b.field, field)
    assert np.array_equal(b.x, x) and np.array_equal(b.y, y)   # rotated_grid restored
    assert (b.x0, b.y0) == (x0, y0)


# ----------------------------------------------------------- polarization="all"
@pytest.mark.parametrize("pol_dim", [2, 3])
def test_all_polarizations_stack_the_unit_bases(beam_factory, pol_dim):
    b = beam_factory(pol_dim=pol_dim, Dx=48)
    full = hg_basis(b, 2, polarization="all", angle=0.3)
    assert full.shape == (pol_dim, 3, 3, pol_dim, b.Dy, b.Dx)
    for p in range(pol_dim):
        _assert_same(_reference_basis(b, 2, _unit(pol_dim, p), angle=0.3), full[p])


def test_all_polarizations_have_no_crosstalk(beam_factory):
    b = beam_factory(pol_dim=2, Dx=48)
    full = hg_basis(b, 1, polarization="all")
    assert not full[0, ..., 1, :, :].any()      # H set has no Ey
    assert not full[1, ..., 0, :, :].any()      # V set has no Ex


# ------------------------------------------------------------- other bases
def test_other_basis_shapes(beam_factory):
    b = beam_factory(Dx=64)
    assert lg_basis(b, 2).shape[-2:] == (b.Dy, b.Dx)
    assert bessel_basis(b, 2).shape[0] == 5 and bessel_basis(b, 2).shape[-2:] == (b.Dy, b.Dx)


# ------------------------------------------------------ build from coefficients
@pytest.mark.parametrize("pol_dim", [1, 2, 3])
def test_build_from_coefficients_reconstructs_modes(beam_factory, pol_dim):
    pol = _unit(pol_dim)
    b = beam_factory(pol_dim=pol_dim, Dx=64)
    basis = hg_basis(b, 2, polarization=pol)
    coefs = np.zeros((3, 3), complex); coefs[1, 0] = 1

    rebuilt = beam_factory(pol_dim=pol_dim, Dx=64).build_from_coefs_and_basis(coefs, basis)
    expected = beam_factory(pol_dim=pol_dim, Dx=64); expected.hg(1, 0, polarization=pol)
    assert np.allclose(rebuilt.field, expected.field)

    coefs[:] = 0; coefs[0, 0], coefs[2, 1] = 0.6, 0.8j
    combo = beam_factory(pol_dim=pol_dim, Dx=64).build_from_coefs_and_basis(coefs, basis)
    assert np.allclose(combo.field, 0.6 * basis[0, 0] + 0.8j * basis[2, 1])


def test_build_from_coefficients_pol_index(beam_factory):
    b = beam_factory(pol_dim=2, Dx=48)
    basis = hg_basis(b, 1, polarization=[1, 1])         # both Ex and Ey populated
    coefs = np.ones((2, 2), complex)

    only_ey = b.copy().build_from_coefs_and_basis(coefs, basis, pol_index=1)
    assert not only_ey.Ex.any() and only_ey.Ey.any()

    every = b.copy().build_from_coefs_and_basis(coefs, basis, pol_index=None)
    assert np.array_equal(every.Ex, every.Ey) and every.Ex.any()


@pytest.mark.parametrize("pol_dim", [2, 3])
def test_build_from_coefficients_with_all_polarizations(beam_factory, pol_dim):
    b = beam_factory(pol_dim=pol_dim, Dx=48)
    basis = hg_basis(b, 1, polarization="all")          # (P, 2, 2, P, Dy, Dx)
    for p in range(pol_dim):
        coefs = np.zeros((pol_dim, 2, 2), complex); coefs[p, 1, 0] = 1
        out = b.copy().build_from_coefs_and_basis(coefs, basis)
        assert np.allclose(out.field, basis[p, 1, 0])
        assert not np.delete(out.field, p, axis=0).any()    # only component p populated


def test_build_from_coefficients_rejects_mismatched_shapes(beam_factory):
    b = beam_factory(pol_dim=2, Dx=48)
    basis = hg_basis(b, 2, polarization=[1, 0])         # leading axes (3, 3)
    with pytest.raises(ValueError):
        b.copy().build_from_coefs_and_basis(np.ones((2, 2)), basis)
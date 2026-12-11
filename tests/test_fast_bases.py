"""New LG / Bessel bases and projectors vs. the per-mode generators."""
import numpy as np
import pytest

from structured_optics import (bessel_basis, hg_basis, hg_proj, lg_basis, lg_proj, overlap)


def _unit(pol_dim, k=0):
    v = [0] * pol_dim
    v[k] = 1
    return v


def _assert_same(expected, got, tol=1e-10):
    assert got.shape == expected.shape
    np.testing.assert_allclose(got, expected, rtol=0, atol=tol * np.abs(expected).max())


def _ref_lg_basis(b, N, pol, angle=0, z=0, waist=None):
    aux = b.copy_clean()
    if waist is not None:
        aux.waist = waist
    out = np.empty((N + 1, N + 1, b.pol, b.Dy, b.Dx), complex)
    for n in range(N + 1):
        for m in range(N + 1):
            aux.lg(m - n, min(n, m), z=z, angle=angle, polarization=pol)
            out[n, m] = aux.field
    return out


def _ref_bessel_basis(b, Nmax, pol, angle=0, z=0, waist=None):
    aux = b.copy_clean()
    if waist is not None:
        aux.waist = waist
    out = np.empty((2 * Nmax + 1, b.pol, b.Dy, b.Dx), complex)
    for i in range(2 * Nmax + 1):
        aux.nbessel(i - Nmax, z=z, angle=angle, polarization=pol)
        out[i] = aux.field
    return out


@pytest.mark.parametrize("angle", [0, 0.3, -0.7, np.pi / 2, 2 * np.pi])
@pytest.mark.parametrize("pol_dim", [1, 2, 3])
def test_lg_basis_matches_per_mode_lg(beam_factory, angle, pol_dim):
    b = beam_factory(pol_dim=pol_dim, Dx=64)
    pol = _unit(pol_dim, pol_dim - 1)
    _assert_same(_ref_lg_basis(b, 3, pol, angle=angle), lg_basis(b, 3, polarization=pol, angle=angle))


def test_lg_basis_z_waist_offcenter_jones(beam_factory):
    b = beam_factory(pol_dim=2, Dx=64, x0=1e-4, y0=-2e-4)
    _assert_same(_ref_lg_basis(b, 3, [1, 1j], angle=0.4, z=0.05, waist=8e-4),
                 lg_basis(b, 3, polarization=[1, 1j], angle=0.4, z=0.05, waist=8e-4))


def test_lg_basis_all_and_norm1(beam_factory):
    b = beam_factory(pol_dim=2, Dx=48)
    full = lg_basis(b, 2, polarization="all", angle=0.3)
    assert full.shape == (2, 3, 3, 2, b.Dy, b.Dx)
    for p in range(2):
        _assert_same(_ref_lg_basis(b, 2, _unit(2, p), angle=0.3), full[p])
    assert np.abs(lg_basis(b, 2, polarization=[1, 0], norm1=True)).max() == pytest.approx(1.0)


@pytest.mark.parametrize("angle", [0, 0.3, -0.7, np.pi / 2, 2 * np.pi])
@pytest.mark.parametrize("pol_dim", [1, 2, 3])
def test_bessel_basis_matches_per_mode(beam_factory, angle, pol_dim):
    b = beam_factory(pol_dim=pol_dim, Dx=64)
    pol = _unit(pol_dim, pol_dim - 1)
    _assert_same(_ref_bessel_basis(b, 2, pol, angle=angle), bessel_basis(b, 2, polarization=pol, angle=angle))


def test_bessel_basis_z_waist_offcenter_jones(beam_factory):
    b = beam_factory(pol_dim=2, Dx=64, x0=1e-4, y0=-2e-4)
    _assert_same(_ref_bessel_basis(b, 2, [1, 1], angle=0.4, z=0.05, waist=8e-4),
                 bessel_basis(b, 2, polarization=[1, 1], angle=0.4, z=0.05, waist=8e-4))


def _ref_hg_proj(b, N, pol, angle):
    aux = b.copy_clean(); ov = np.zeros((N + 1, N + 1), complex)
    for n in range(N + 1):
        for m in range(N + 1):
            aux.hg(n, m, polarization=pol, angle=angle)
            ov[n, m] = overlap(b, aux)
    return ov


def _ref_lg_proj(b, N, pol, angle):
    aux = b.copy_clean(); ov = np.zeros((2 * N + 1, N // 2 + 1), complex)
    for l in range(-N, N + 1):
        for p in range(N // 2 + 1):
            aux.lg(l, p, polarization=pol, angle=angle)
            ov[l + N, p] = overlap(b, aux)
    return ov


@pytest.mark.parametrize("angle", [0, 0.3])
@pytest.mark.parametrize("pol", [None, [1, 0], [0, 1], [1, 1j]])
def test_hg_proj_matches_overlap_loop(random_beam_factory, angle, pol):
    b = random_beam_factory(pol_dim=2, Dx=48, Dy=40)
    n, m, ov = hg_proj(b, 3, polarization=pol, angle=angle)
    np.testing.assert_allclose(ov, _ref_hg_proj(b, 3, pol, angle), atol=1e-10)
    assert (n[2, 1], m[2, 1]) == (2, 1)


@pytest.mark.parametrize("angle", [0, 0.3])
@pytest.mark.parametrize("pol", [None, [0, 1], [1, 1j]])
def test_lg_proj_matches_overlap_loop(random_beam_factory, angle, pol):
    b = random_beam_factory(pol_dim=2, Dx=48, Dy=40)
    l, p, ov = lg_proj(b, 4, polarization=pol, angle=angle)
    np.testing.assert_allclose(ov, _ref_lg_proj(b, 4, pol, angle), atol=1e-10)
    assert (l[6, 1], p[6, 1]) == (2, 1)


def test_projection_all_polarizations(random_beam_factory):
    b = random_beam_factory(pol_dim=2, Dx=48, Dy=40)
    _, _, ov = hg_proj(b, 2, polarization="all")
    assert ov.shape == (2, 3, 3)
    for p in range(2):
        np.testing.assert_allclose(ov[p], _ref_hg_proj(b, 2, _unit(2, p), 0), atol=1e-10)


def test_projection_does_not_modify_beam_or_grid(random_beam_factory):
    b = random_beam_factory(pol_dim=2, Dx=48, Dy=40)
    f, x, y = b.field.copy(), np.array(b.x), np.array(b.y)
    hg_proj(b, 2, angle=0.3); lg_proj(b, 2, angle=0.3)
    assert np.array_equal(b.field, f) and np.array_equal(b.x, x) and np.array_equal(b.y, y)


# ------------------------------------------------------------------- lp_basis
from structured_optics import Beam, lp_basis


def _fiber(pol_dim=2, Dx=96, **kw):
    return Beam(nix=40e-6, Dx=Dx, waist=8e-6, lamb=1.064e-6, pol_dim=pol_dim, **kw)   # V ~ 8


def _ref_lp(b, labels, kind, pol, angle=0):
    aux = b.copy_clean()
    out = []
    for lab in labels:
        if kind == "cos_sin":
            aux.lp(lab[0], lab[1], 1.45, 1.44, parity=lab[2], angle=angle, polarization=pol)
        else:
            aux.lp_hel(lab[0], lab[1], 1.45, 1.44, angle=angle, polarization=pol)
        out.append(aux.field.copy())
    return np.array(out)


@pytest.mark.parametrize("angle", [0, 0.3, -0.7, np.pi / 2, 2 * np.pi])
@pytest.mark.parametrize("kind", ["cos_sin", "helical"])
def test_lp_basis_matches_per_mode(angle, kind):
    b = _fiber()
    pol = [1, 0]
    basis, labels = lp_basis(b, 1.45, 1.44, polarization=pol, kind=kind, angle=angle)
    assert basis.shape == (len(labels), 2, b.Dy, b.Dx) and len(labels) > 6
    _assert_same(_ref_lp(b, labels, kind, pol, angle), basis)


@pytest.mark.parametrize("pol_dim", [1, 3])
def test_lp_basis_polarization_components(pol_dim):
    b = _fiber(pol_dim=pol_dim)
    pol = _unit(pol_dim, pol_dim - 1)
    basis, labels = lp_basis(b, 1.45, 1.44, polarization=pol, angle=0.4)
    _assert_same(_ref_lp(b, labels, "cos_sin", pol, 0.4), basis)


def test_lp_basis_mode_set_and_labels():
    b = _fiber()
    _, cs = lp_basis(b, 1.45, 1.44)
    _, hel = lp_basis(b, 1.45, 1.44, kind="helical")
    assert len(cs) == len(hel)                                   # same number of modes
    assert cs[0] == (0, 1, "cos") and (1, 1, "sin") in cs
    assert (0, 2) in hel and (-1, 1) in hel and (1, 1) in hel
    assert not any(l == 0 and p == "sin" for l, _, p in cs)
    for lab in cs:                                               # every mode is a valid guided mode
        b.copy_clean().lp(lab[0], lab[1], 1.45, 1.44, parity=lab[2])   # raises if not guided
    with pytest.raises(ValueError):                              # first mode beyond the guided set
        b.copy_clean().lp(max(l for l, _, _ in cs) + 1, 1, 1.45, 1.44)


def test_lp_basis_lmax_mmax_all_and_norm1():
    b = _fiber()
    basis, labels = lp_basis(b, 1.45, 1.44, polarization=[1, 0], lmax=1, mmax=1)
    assert labels == [(0, 1, "cos"), (1, 1, "cos"), (1, 1, "sin")]
    full, labels = lp_basis(b, 1.45, 1.44, polarization="all", kind="helical", lmax=2)
    assert full.shape == (2, len(labels), 2, b.Dy, b.Dx)
    for p in range(2):
        _assert_same(_ref_lp(b, labels, "helical", _unit(2, p)), full[p])
    assert np.abs(lp_basis(b, 1.45, 1.44, norm1=True)[0]).max() == pytest.approx(1.0)


def test_lp_basis_errors_and_no_side_effects():
    b = _fiber()
    with pytest.raises(ValueError):
        lp_basis(b, 1.44, 1.45)
    with pytest.raises(ValueError):
        lp_basis(b, 1.45, 1.44, kind="linear")
    b.hg(1, 0, polarization=[1, 0]); f = b.field.copy(); x = np.array(b.x)
    lp_basis(b, 1.45, 1.44, angle=0.3)
    assert np.array_equal(b.field, f) and np.array_equal(b.x, x)

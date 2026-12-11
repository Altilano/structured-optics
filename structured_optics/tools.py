import numpy as np
from structured_optics.utils import (
    rotated_mode, _hg_modes, _lg_nm_modes, _lg_lp_modes, _bessel_modes, _lp_modes,
    _apply_polarization, _project,
)

__all__ = ["overlap", "int_overlap", "hg_proj", "lg_proj", "hg_basis", "lg_basis", "bessel_basis", "lp_basis"]

#Tools for overlaps between beams.
def overlap(first_beam:object, second_beam:object)->complex:
    """
    Compute the (complex) field overlap integral between two beams.

    Only gives a physically meaningful result if both beams share the
    same grid, i.e. the same `nix`/`niy` (half-window size) and the
    same `Dx`/`Dy` (sample count).

    Parameters
    ----------
    first_beam : object
        First Beam instance.
    second_beam : object
        Second Beam instance.

    Returns
    -------
    complex
        The normalized overlap integral
        ``sum(E1 * conj(E2)) * dx * dy / sqrt(P1 * P2)``, where
        `dx = 2*nix/(Dx-1)`, `dy = 2*niy/(Dy-1)`, and `P1`, `P2` are each
        beam's total power.
    """
    # calculate overlap between two beams, only properly works if ni and D of beams are equal.
    return np.sum(first_beam.field*np.conjugate(second_beam.field))*first_beam.dx*first_beam.dy/np.sqrt(first_beam.Power()*second_beam.Power())

def int_overlap(first_beam:object, second_beam:object)->float:
    """
    Compute the (real-valued, incoherent) intensity overlap between two
    beams.

    Unlike `overlap`, this compares intensity profiles rather than
    complex fields, so it discards phase information and is insensitive
    to a relative phase between the two beams. Only gives a physically
    meaningful result if both beams share the same grid, i.e. the same
    `nix`/`niy` and `Dx`/`Dy`.

    Parameters
    ----------
    first_beam : object
        First Beam instance.
    second_beam : object
        Second Beam instance.

    Returns
    -------
    float
        The normalized intensity overlap
        ``sum(I1 * I2) * dx * dy / (P1 * P2)``, where `dx = 2*nix/(Dx-1)`,
        `dy = 2*niy/(Dy-1)`, and `P1`, `P2` are each beam's total power.
    """
    return np.sum(first_beam.int_profile()*second_beam.int_profile())*first_beam.dx*first_beam.dy/(first_beam.Power()*second_beam.Power())



#Tools for mode decomposition.
#
# The basis builders and the projectors share the same scalar-mode generators
# (see utils.py), so a projection onto a basis is consistent with building it.
# All of them accept `angle` (added by `rotated_mode`): the modes' axes are
# rotated by evaluating them on `Beam.rotated_grid(angle)`.

@rotated_mode
def hg_proj(Beam, N, polarization=None):
    """
    Project `Beam` onto the Hermite-Gaussian (HG) basis, up to order N
    in each index.

    The overlaps are computed from the scalar HG modes without building
    the polarization-expanded basis, so memory use is that of one
    (N+1, N+1, Dy, Dx) array.

    Parameters
    ----------
    Beam : object
        Beam instance to decompose. Not modified.
    N : int
        Maximum HG index (inclusive) along both `n` and `m`; the basis
        used has (N+1) x (N+1) modes.
    polarization : array_like, {"all"} or None, optional
        Polarization of the basis modes (Jones vector of length
        `Beam.pol`, normalized to unit length; None means Ex only). If
        "all", the projection is done for every unit polarization e_p
        and stacked along a new leading axis.
    angle : float, optional
        Added by ``rotated_mode``. Rotation of the modes' axes (radians)
        relative to the beam's x/y axes. Default 0.

    Returns
    -------
    n, m : np.ndarray
        Index grids of shape (N+1, N+1) with ``n[i, j] = i`` and
        ``m[i, j] = j``, so ``overlaps[n, m]`` is indexed consistently.
    overlaps : np.ndarray
        Complex array of shape (N+1, N+1), or (pol, N+1, N+1) for
        ``polarization="all"``, where ``overlaps[n, m]`` is
        `overlap(Beam, HG_{n,m})`.
    """
    overlaps = _project(Beam, _hg_modes(Beam, N), polarization)
    n, m = np.meshgrid(np.arange(N + 1), np.arange(N + 1), indexing="ij")
    return n, m, overlaps


@rotated_mode
def lg_proj(Beam, N, polarization=None):
    """
    Project `Beam` onto the Laguerre-Gaussian (LG) basis, with azimuthal
    index l ranging over -N..N and radial index p ranging over
    0..floor(N/2).

    Parameters
    ----------
    Beam : object
        Beam instance to decompose. Not modified.
    N : int
        Controls the range of azimuthal indices (`l` from -N to N) and
        radial indices (`p` from 0 to N//2).
    polarization : array_like, {"all"} or None, optional
        Polarization of the basis modes (Jones vector of length
        `Beam.pol`, normalized to unit length; None means Ex only). If
        "all", the projection is done for every unit polarization e_p
        and stacked along a new leading axis.
    angle : float, optional
        Added by ``rotated_mode``. Rotation of the modes' axes (radians)
        relative to the beam's x/y axes. Default 0.

    Returns
    -------
    l, p : np.ndarray
        Meshgrids of the LG mode indices actually used, shape
        (2N+1, N//2+1).
    overlaps : np.ndarray
        Complex array of shape (2N+1, N//2+1), or (pol, 2N+1, N//2+1) for
        ``polarization="all"``, where ``overlaps[l+N, p]`` is
        `overlap(Beam, LG_{l,p})`.
    """
    overlaps = _project(Beam, _lg_lp_modes(Beam, N), polarization)
    p, l = np.meshgrid(np.arange(N//2 + 1), np.arange(-N, N + 1))
    return l, p, overlaps


#Tools for basis construction.

@rotated_mode
def hg_basis(Beam, N, polarization=None, waist=None, norm1=False, z=0):
    """
    Build the Hermite-Gaussian basis HG_{n,m} for all n, m in 0..N.

    The beam is only read (grid, wavelength, waist and center); its field
    is not modified. Each mode is evaluated analytically at propagation
    distance ``z`` and can be rotated with the ``angle`` keyword added by
    the ``rotated_mode`` decorator.

    The modes factorize as u_n(x) * u_m(y), so the 1D factors (Hermite
    functions, Gaussian envelope and Gouy phase) are computed once per
    order and combined by broadcasting, instead of once per (n, m) pair.
    The Hermite functions come from the normalized three-term recurrence.

    Parameters
    ----------
    Beam : Beam
        Template beam defining the grid, wavelength, waist, center
        (``x0``, ``y0``) and number of polarization components
        (``Beam.pol``). Not modified.
    N : int
        Maximum mode index (inclusive) along both x and y.
    polarization : array_like, {"all"} or None, optional
        Polarization of every mode:

        - ``None`` (default): linear along the first component (Ex).
        - array_like of length ``Beam.pol``: Jones vector, normalized to
          unit length (same convention as ``Beam.hg``), so ``[1, 1]`` and
          ``[1, 1j]`` are scaled by 1/sqrt(2). Complex entries allowed.
        - ``"all"``: build the basis for each unit polarization e_p
          (H, V and, if ``Beam.pol == 3``, Z) and stack them along a new
          leading axis.
    waist : float, optional
        Beam waist in meters, overriding ``Beam.waist`` for the whole
        basis. If ``None`` (default), ``Beam.waist`` is used.
    norm1 : bool, optional
        If True, divide the whole array by its maximum absolute value
        (one global scale, not per mode), so the largest amplitude is 1
        and the relative amplitudes between modes are kept. Default False.
    z : float, optional
        Propagation distance from the waist, in meters. Default 0.
    angle : float, optional
        Added by ``rotated_mode``. Rotation of the modes' axes in radians
        relative to the beam's x/y axes. Default 0. The unrotated case
        (``angle % 2*pi == 0``) is the fastest, since the 1D factors stay
        1D until the final product.

    Returns
    -------
    numpy.ndarray
        Complex128 array whose last three axes are
        ``(pol, Beam.Dy, Beam.Dx)``:

        - shape ``(N+1, N+1, Beam.pol, Beam.Dy, Beam.Dx)``, where
          ``basis[n, m]`` is the field of HG(n, m), with ``n`` along x
          and ``m`` along y (in the rotated frame if ``angle != 0``);
        - shape ``(Beam.pol, N+1, N+1, Beam.pol, Beam.Dy, Beam.Dx)`` if
          ``polarization == "all"``, where ``basis[p]`` is the basis for
          the unit polarization e_p.

    Raises
    ------
    ValueError
        If ``polarization`` does not have ``Beam.pol`` components, or is
        the zero vector.

    Notes
    -----
    The output holds (N+1)^2 * Beam.pol * Dy * Dx complex values, 16 bytes
    each. For example, N=3, pol=2 and a 1024x1024 grid is about 0.5 GB,
    and ``"all"`` multiplies that by ``Beam.pol``.

    The result can be combined with ``Beam.build_from_coefs_and_basis``.
    The coefficient array must match the leading axes of the basis:
    ``(N+1, N+1)``, or ``(Beam.pol, N+1, N+1)`` for ``"all"``.

    Examples
    --------
    >>> b = Beam(nix=5e-3, Dx=256, waist=1e-3, lamb=633e-9, pol_dim=2)
    >>> basis = hg_basis(b, 3, polarization=[1, 0])
    >>> basis.shape
    (4, 4, 2, 256, 256)
    >>> basis = hg_basis(b, 3, polarization="all", angle=0.3)
    >>> basis.shape
    (2, 4, 4, 2, 256, 256)
    """
    modes = _hg_modes(Beam, N, z=z, waist=waist)
    return _apply_polarization(modes, Beam, polarization, norm1)


@rotated_mode
def lg_basis(Beam, N, polarization=None, waist=None, norm1=False, z=0):
    """
    Build the Laguerre-Gaussian basis indexed on an (n, m) grid
    (n, m in 0..N) rather than directly by (l, p).

    For each (n, m), the mode is ``LG(l, p)`` with ``l = m - n`` and
    ``p = min(n, m)``. This indexing is a convenience for building a
    square basis array; use `lg_proj` if you need the (l, p) layout.

    The beam is only read; its field is not modified. The envelope, the
    angular factor ``(x + i y)^|l|`` and the Laguerre polynomials (by
    recurrence) are shared between modes instead of recomputed for each.

    Parameters
    ----------
    Beam : Beam
        Template beam defining the grid, wavelength, waist, center and
        number of polarization components. Not modified.
    N : int
        Maximum index (inclusive) along both `n` and `m`.
    polarization : array_like, {"all"} or None, optional
        Jones vector of length `Beam.pol` (normalized to unit length;
        None means Ex only), or "all" for every unit polarization
        stacked along a new leading axis. See `hg_basis`.
    waist : float, optional
        Overrides `Beam.waist` for the whole basis.
    norm1 : bool, optional
        If True, divide the whole array by its maximum absolute value
        (one global scale, not per mode). Default False.
    z : float, optional
        Propagation distance from the waist, in meters. Default 0.
    angle : float, optional
        Added by ``rotated_mode``. Rotation of the modes' axes (radians).
        Default 0.

    Returns
    -------
    np.ndarray
        Complex array of shape (N+1, N+1, Beam.pol, Beam.Dy, Beam.Dx), or
        (Beam.pol, N+1, N+1, Beam.pol, Beam.Dy, Beam.Dx) if
        ``polarization == "all"``, where `basis[n, m]` is the field of
        `LG(l=m-n, p=min(n,m))`.
    """
    modes = _lg_nm_modes(Beam, N, z=z, waist=waist)
    return _apply_polarization(modes, Beam, polarization, norm1)


@rotated_mode
def bessel_basis(Beam, Nmax, polarization=None, waist=None, norm1=False, z=0):
    """
    Build the Bessel-beam basis for orders n = -Nmax..Nmax.

    Each mode is the normalized finite-grid Bessel mode of `nbessel`
    (first zero of J_|n| at ``r = waist``). The beam is only read; its
    field is not modified. J_|n| is evaluated once per |n| and shared by
    +n and -n.

    Parameters
    ----------
    Beam : Beam
        Template beam defining the grid, wavelength, waist, center and
        number of polarization components. Not modified.
    Nmax : int
        Maximum Bessel order magnitude; orders from `-Nmax` to `Nmax`
        (inclusive) are generated, i.e. `2*Nmax + 1` modes total.
    polarization : array_like, {"all"} or None, optional
        Jones vector of length `Beam.pol` (normalized to unit length;
        None means Ex only), or "all" for every unit polarization
        stacked along a new leading axis. See `hg_basis`.
    waist : float, optional
        Overrides `Beam.waist` for the whole basis.
    norm1 : bool, optional
        If True, divide the whole array by its maximum absolute value
        (one global scale, not per mode). Default False.
    z : float, optional
        Propagation distance, in meters. Default 0.
    angle : float, optional
        Added by ``rotated_mode``. Rotation of the modes' axes (radians).
        Default 0.

    Returns
    -------
    np.ndarray
        Complex array of shape (2*Nmax+1, Beam.pol, Beam.Dy, Beam.Dx), or
        (Beam.pol, 2*Nmax+1, Beam.pol, Beam.Dy, Beam.Dx) if
        ``polarization == "all"``, where `basis[i]` is the Bessel beam of
        order `i - Nmax`.
    """
    modes = _bessel_modes(Beam, Nmax, z=z, waist=waist)
    return _apply_polarization(modes, Beam, polarization, norm1)


@rotated_mode
def lp_basis(Beam, n_core, n_clad, polarization=None, kind="cos_sin",
             lmax=None, mmax=None, waist=None, norm1=False):
    """
    Build the basis of guided LP modes of a step-index fiber.

    The fiber core radius is ``Beam.waist`` (or ``waist``) and the
    wavelength is ``Beam.lamb``, as in `Beam.lp` / `Beam.lp_hel`. Only the
    modes that propagate (V above their cutoff) are included, so the number
    of modes depends on the fiber: unlike `hg_basis`, the basis is a flat
    list of modes, described by the returned ``labels``. The beam is only
    read; its field is not modified.

    Per (l, m), the radial profile is computed once and shared by cos/sin
    (or +l/-l), and the characteristic equation is solved once per l.

    Parameters
    ----------
    Beam : Beam
        Template beam defining the grid, wavelength, core radius
        (``Beam.waist``), center and number of polarization components.
        Not modified.
    n_core, n_clad : float
        Refractive indices of the fiber core and cladding
        (``n_core > n_clad``).
    polarization : array_like, {"all"} or None, optional
        Jones vector of length `Beam.pol` (normalized to unit length;
        None means Ex only), or "all" for every unit polarization stacked
        along a new leading axis. See `hg_basis`.
    kind : {"cos_sin", "helical"}, optional
        Choice of azimuthal basis. Default "cos_sin".

        - ``"cos_sin"``: LP_lm^cos ~ cos(l phi) and LP_lm^sin ~ sin(l phi);
          l = 0 has a single mode (cos).
        - ``"helical"``: LP_lm with signed l, ~ e^{i l phi}, as `Beam.lp_hel`
          (l and -l are the two helicities); l = 0 has a single mode.
          Each helical mode is (cos + i sin)/sqrt(2) (and its conjugate).
    lmax : int, optional
        Maximum |l| to include. Default: every guided l.
    mmax : int, optional
        Maximum radial index m to include. Default: every guided m.
    waist : float, optional
        Core radius, overriding `Beam.waist`.
    norm1 : bool, optional
        If True, divide the whole array by its maximum absolute value
        (one global scale, not per mode). Default False.
    angle : float, optional
        Added by ``rotated_mode``. Rotation of the modes' axes (radians).
        Default 0.

    Returns
    -------
    basis : np.ndarray
        Complex array of shape (K, Beam.pol, Beam.Dy, Beam.Dx), or
        (Beam.pol, K, Beam.pol, Beam.Dy, Beam.Dx) if
        ``polarization == "all"``. `basis[i]` is the mode described by
        ``labels[i]``. The modes have the amplitude of `Beam.lp` /
        `Beam.lp_hel` (not individually normalized).
    labels : list of tuple
        ``(l, m, "cos" | "sin")`` for ``kind="cos_sin"``, or ``(l, m)`` with
        signed ``l`` for ``kind="helical"``; sorted by l, then m.

    Raises
    ------
    ValueError
        If ``n_core <= n_clad``, ``kind`` is not valid, or
        ``polarization`` has the wrong shape.

    Examples
    --------
    >>> b = Beam(nix=40e-6, Dx=128, waist=8e-6, lamb=1.064e-6, pol_dim=2)
    >>> basis, labels = lp_basis(b, 1.45, 1.44, polarization=[1, 0])
    >>> basis, labels = lp_basis(b, 1.45, 1.44, kind="helical", lmax=2)
    """
    modes, labels = _lp_modes(Beam, n_core, n_clad, kind=kind, lmax=lmax,
                              mmax=mmax, waist=waist)
    return _apply_polarization(modes, Beam, polarization, norm1), labels

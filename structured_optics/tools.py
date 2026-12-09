import numpy as np
from structured_optics.utils import _hg_axes, _outer, _pol_choice
from structured_optics.modes import rotated_mode

__all__ = ["overlap", "int_overlap", "hg_proj", "lg_proj", "hg_basis", "lg_basis", "bessel_basis"]

#Tools for 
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

def hg_proj(Beam,N, polarization=None, angle = 0):
    """
    Project `Beam` onto the Hermite-Gaussian (HG) basis, up to order N
    in each index.

    Parameters
    ----------
    Beam : object
        Beam instance to decompose. Not modified.
    N : int
        Maximum HG index (inclusive) along both `n` and `m`; the basis
        used has (N+1) x (N+1) modes.

    Returns
    -------
    n, m : np.ndarray
        Meshgrids (each of shape (N+1, N+1)) of the HG mode indices.
    overlaps : np.ndarray
        Complex array of shape (N+1, N+1) where `overlaps[n, m]` is
        `overlap(Beam, HG_{n,m})`, i.e. the complex overlap of `Beam`
        with the HG mode of indices (n, m).
    """
    overlaps = np.zeros((N+1, N+1), dtype='complex')
    auxiliary_beam  = Beam.copy_clean()
    for n in range(N+1):
        for m in range(N+1):
            auxiliary_beam.hg(n,m, polarization=polarization, angle=angle)
            overlaps[n,m] = overlap(Beam, auxiliary_beam)
    n, m =  np.meshgrid(np.arange(0, N+1, 1), np.arange(0, N+1, 1))
    return n, m, overlaps
    

def lg_proj(Beam, N, polarization=None, angle = 0):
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

    Returns
    -------
    l, p : np.ndarray
        Meshgrids of the LG mode indices actually used.
    overlaps : np.ndarray
        Complex array of shape (2N+1, N//2 + 1) where
        `overlaps[l+N, p]` is `overlap(Beam, LG_{l,p})`, i.e. the
        complex overlap of `Beam` with the LG mode of indices (l, p).
    """
    overlaps = np.zeros((int(2*N)+1, int(N/2)+1), dtype='complex')
    auxiliary_beam  = Beam.copy_clean()
    for l in np.arange(-N, N+1, 1):
        for p in range(int(N/2)+1):
            auxiliary_beam.lg(l,p, polarization=polarization, angle=angle)
            overlaps[l+N,p] = overlap(Beam, auxiliary_beam)
    p, l = np.meshgrid(np.arange(0, int(N/2)+1, 1), np.arange(-N, N+1, 1))
    return l, p, overlaps
    

@rotated_mode
def fast_hg_modes(Beam, N, z=0, waist=None, wx=None, wy=None):
    w = Beam.waist if waist is None else waist
    wx = w if wx is None else wx
    wy = w if wy is None else wy
    ux, uy, phase = _hg_axes(Beam, N, N, wx, wy, z)    # 3 values, no `sep`
    return _outer(ux, uy)*phase                        # (N+1, N+1, Dy, Dx)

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
    modes = fast_hg_modes(Beam, N, z=z, waist=waist)  
    if isinstance(polarization, str) and polarization == "all":
        jones = np.eye(Beam.pol, dtype=complex)
        basis = modes[None, :, :, None]*jones[:, None, None, :, None, None]
    else:
        jones = _pol_choice(Beam, polarization)
        basis = modes[:, :, None]*jones[None, None, :, None, None]
    if norm1:
        basis = basis/np.max(np.abs(basis))
    return basis


def lg_basis(Beam, N, polarization=None, angle=0, waist=None, norm1=False):
    """
    Build an array of Laguerre-Gaussian basis mode fields, indexed on
    an (n, m) grid (n, m in 0..N) rather than directly by (l, p).

    For each (n, m), the LG mode used is `LG(l, p)` with
    `l = m - n` and `p = min(n, m)` -- i.e. moving along a row/column
    of the (n, m) grid sweeps through LG modes of varying azimuthal
    index at a fixed "diagonal" relationship to the radial index. This
    indexing is a convenience for building a square basis array; see
    the `l`, `p` computed inside the loop if you need the actual LG
    indices for a given (n, m).

    Parameters
    ----------
    Beam : object
        Template Beam instance (grid, wavelength, etc. are taken from
        it via `Beam.copy_clean()`); not modified.
    N : int
        Maximum index (inclusive) along both `n` and `m`.
    waist : float, optional
        If given, overrides the auxiliary beam's waist before
        generating each mode. If `None` (default), the template
        beam's own waist is used.
    norm1 : bool, optional
        If True, the whole basis array is divided by its maximum value
        (a single global normalization, not a per-mode one). Defaults
        to False.

    Returns
    -------
    np.ndarray
        Complex array of shape (N+1, N+1, Beam.Dy, Beam.Dx), where
        `basis[n, m]` is the transverse `Ex` field of the
        `LG(l=m-n, p=min(n,m))` mode.
    """
    aux = Beam.copy_clean()
    if waist != None:
        aux.waist = waist
    basis = np.empty((N+1, N+1, Beam.pol, Beam.Dy, Beam.Dx), dtype = 'complex')
    for n in range(N+1):
        for m in range(N+1):
            l = m-n
            p = min(n,m)
            aux.lg(l, p, polarization=polarization, angle=angle)
            basis[n, m] = aux.field
    if norm1 == True:
        basis = basis/np.max(basis)
    return basis

def bessel_basis(Beam, Nmax, polarization=None, angle=0, waist=None, norm1=False):
    """
    Build an array of Bessel-beam basis fields, for orders
    n = -Nmax..Nmax.

    Parameters
    ----------
    Beam : object
        Template Beam instance (grid, wavelength, etc. are taken from
        it via `Beam.copy_clean()`); not modified.
    Nmax : int
        Maximum Bessel order magnitude; orders from `-Nmax` to `Nmax`
        (inclusive) are generated, i.e. `2*Nmax + 1` modes total.
    waist : float, optional
        If given, overrides the auxiliary beam's waist before
        generating each mode. If `None` (default), the template
        beam's own waist is used.
    norm1 : bool, optional
        If True, the whole basis array is divided by the maximum of
        its absolute value (a single global normalization, not a
        per-mode one). Defaults to False.

    Returns
    -------
    np.ndarray
        Complex array of shape (2*Nmax+1, Beam.Dy, Beam.Dx), where
        `basis[n]` is the full field of the Bessel beam of order
        `n - Nmax`.
    """
    aux = Beam.copy_clean()
    if waist is not None:
        aux.waist = waist
    # basis[n] = Bessel beam of order n
    basis = np.empty((2*Nmax+1, aux.pol, aux.Dy, aux.Dx), dtype='complex')
    for n in range(2*Nmax+1):
        aux.nbessel(n-Nmax, polarization=polarization, angle=angle)   # or aux.nbessel(n, theta=...)
        basis[n] = aux.field
    if norm1:
        basis = basis / np.max(np.abs(basis))
    return basis



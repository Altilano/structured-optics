import numpy as np
from scipy.special import hermite, genlaguerre, jv, j0, j1, kv, jn_zeros, gammaln
from scipy.optimize import brentq
from functools import wraps
import math




#utils for modes

def rotated_mode(func):  #add angle to rotate modes analyticaly
    """
    Decorator that adds an `angle` keyword argument to a mode-generating
    method, rotating the mode analytically by temporarily rotating the
    beam's coordinate grid.

    Parameters
    ----------
    func : callable
        A method with signature `func(Beam, *args, **kwargs)` that sets
        `Beam`'s field to some mode (e.g. `Beam.hg`, `Beam.lg`).

    Returns
    -------
    callable
        A wrapped version of `func` that accepts an additional `angle`
        keyword (default 0, in radians). If `angle % (2*pi) != 0`, `func`
        is called inside `Beam.rotated_grid(angle)` (i.e. with the
        coordinate grid rotated by `angle` for the duration of the
        call); otherwise `func` is called normally with no rotation.
    """

    @wraps(func)
    def wrapper(Beam, *args, angle=0, **kwargs):
        if angle%(2*np.pi) != 0:
            with Beam.rotated_grid(angle):
                return func(Beam, *args, **kwargs)
        else:
            return func(Beam, *args, **kwargs)

    return wrapper

def _pol_choice(Beam, polarization):
    """
    Unit-norm polarization vector of length Beam.pol, matching what
    Beam.hg / _set_mode does (the Jones vector is normalized to unit length).
    polarization=None -> Ex only.
    """
    if polarization is None:
        v = np.zeros(Beam.pol, dtype=complex)
        v[0] = 1.0
        return v
    v = np.asarray(polarization, dtype=complex)
    if v.shape != (Beam.pol,):
        raise ValueError(f"polarization must have {Beam.pol} components, got {v.shape}.")
    norm = np.linalg.norm(v)
    if norm == 0:
        raise ValueError("polarization vector must not be zero.")
    return v / norm

def _hg_axis(coord, order, w0, z, lamb):
    """
    1D HG factors u_n(coord), n = 0..order, including the Gouy/curvature
    phase and amplitude. Returns shape (order+1, *coord.shape).
    """
    k = 2*np.pi/lamb
    zr = np.pi*w0**2/lamb
    q0 = 1j*zr
    q = -z + q0
    wz = w0*np.sqrt(1 + (z/zr)**2)

    xi = np.sqrt(2)*coord/wz

    # psi_n = H_n(xi)/sqrt(2^n n!), normalized recurrence (stable for large n)
    psi = np.empty((order + 1,) + coord.shape, dtype=complex)
    psi[0] = 1.0
    if order >= 1:
        psi[1] = np.sqrt(2)*xi
    for n in range(1, order):
        psi[n+1] = np.sqrt(2/(n+1))*xi*psi[n] - np.sqrt(n/(n+1))*psi[n-1]

    gouy = (-np.conjugate(q)/q)**(np.arange(order + 1)/2)
    gouy = gouy.reshape((-1,) + (1,)*coord.ndim)

    C0 = np.sqrt(np.sqrt(2/np.pi)*q0/(q*w0))
    env = C0*np.exp(-1j*k*coord**2/(2*q))
    return gouy*psi*env

def _hg_axes(Beam, N, M, wx, wy, z):
    """
    2d version of _hg_axis, returning the 1D HG factors along x and y."""
    x = np.asarray(Beam.x) - Beam.x0      # (1, Dx), or (Dy, Dx) inside rotated_grid
    y = np.asarray(Beam.y) - Beam.y0      # (Dy, 1), or (Dy, Dx) inside rotated_grid
    ux = _hg_axis(x, N, wx, z, Beam.lamb)
    uy = _hg_axis(y, M, wy, z, Beam.lamb)
    phase = np.exp(1j*2*np.pi/Beam.lamb*z)
    return ux, uy, phase

def _outer(ux, uy):
    """ux: (A, *cx), uy: (B, *cy) -> (A, B, Dy, Dx) by broadcasting."""
    return ux[:, None]*uy[None, :]


# ---------------------------------------------------------------------------
# Helpers for the fast basis builders and projectors (see tools.py).
#
# All "scalar mode" helpers below are NOT decorated with `rotated_mode`: they
# read `Beam.x` / `Beam.y`, which are already rotated when the public function
# in tools.py (decorated) runs inside `Beam.rotated_grid(angle)`.
# ---------------------------------------------------------------------------

def _hg_modes(Beam, N, z=0, waist=None, wx=None, wy=None):
    """
    Scalar Hermite-Gaussian modes HG(n, m), n, m in 0..N, on the beam's
    current grid. Shape (N+1, N+1, Dy, Dx); `[n, m]` has n along x, m along y.

    `waist` overrides `Beam.waist`; `wx`, `wy` (default `waist`) give an
    astigmatic basis. Same maths as `modes.hg` / `modes.hg_astigmatic`.
    """
    w = Beam.waist if waist is None else waist
    wx = w if wx is None else wx
    wy = w if wy is None else wy
    ux, uy, phase = _hg_axes(Beam, N, N, wx, wy, z)
    return _outer(ux, uy)*phase


def _lg_fields(Beam, amax, pmax, z, waist):
    """
    Generator of (l, p, field) for |l| <= amax and p <= pmax(|l|), with the
    same maths as `modes.lg` (field shape (Dy, Dx)).

    What is shared between modes:
      * the Gaussian envelope and the z-dependent curvature phase (once);
      * the angular factor r^|l| e^{i l phi}, which equals
        (sqrt(2)/w * (x + i y))^|l| for l >= 0 and its complex conjugate for
        l < 0, built by repeated multiplication (no arctan2 / powers);
      * the radial factor of +l and -l (identical), computed once;
      * the generalized Laguerre polynomials L_p^|l|, from the three-term
        recurrence p L_p = (2p-1+a-s) L_{p-1} - (p-1+a) L_{p-2}.
    """
    w0 = Beam.waist if waist is None else waist
    zr = np.pi*w0**2/Beam.lamb
    k = 2*np.pi/Beam.lamb
    w = w0*np.sqrt(1 + (z/zr)**2)
    R = z**2 + zr**2                                   # same "R" as in `modes.lg`
    zeta = np.arctan(z/zr)                             # Gouy phase per unit mode order

    x = np.asarray(Beam.x) - Beam.x0                   # (1, Dx); (Dy, Dx) if rotated
    y = np.asarray(Beam.y) - Beam.y0                   # (Dy, 1); (Dy, Dx) if rotated
    r2 = x**2 + y**2
    shared = np.exp(-r2/w**2 + 1j*(k*z + k*z*r2/(2*R)))
    s = 2*r2/w**2
    zc = (np.sqrt(2)/w)*(x + 1j*y)
    zc_pow = np.ones_like(zc)                          # zc**a

    for a in range(amax + 1):
        L_prev, L = None, np.ones_like(s)              # L_0^a = 1
        for p in range(pmax(a) + 1):
            if p > 0:
                L, L_prev = ((2*p - 1 + a - s)*L
                             - ((p - 1 + a)*L_prev if p > 1 else 0))/p, L
            cte = np.exp(0.5*(np.log(2/np.pi) + gammaln(p + 1) - gammaln(p + a + 1)))/w
            radial = (cte*np.exp(-1j*(a + 2*p + 1)*zeta))*(shared*L)
            yield a, p, radial*zc_pow
            if a:
                yield -a, p, radial*np.conj(zc_pow)
        zc_pow = zc_pow*zc


def _lg_nm_modes(Beam, N, z=0, waist=None):
    """
    Scalar LG modes on the (n, m) grid, n, m in 0..N, with l = m - n and
    p = min(n, m). Shape (N+1, N+1, Dy, Dx).
    """
    modes = np.zeros((N + 1, N + 1, Beam.Dy, Beam.Dx), dtype=complex)
    for l, p, F in _lg_fields(Beam, N, lambda a: N - a, z, waist):
        n, m = (p, p + l) if l >= 0 else (p - l, p)
        modes[n, m] = F
    return modes


def _lg_lp_modes(Beam, N, z=0, waist=None):
    """
    Scalar LG modes indexed `[l + N, p]`, l in -N..N, p in 0..N//2.
    Shape (2N+1, N//2+1, Dy, Dx).
    """
    modes = np.empty((2*N + 1, N//2 + 1, Beam.Dy, Beam.Dx), dtype=complex)
    for l, p, F in _lg_fields(Beam, N, lambda a: N//2, z, waist):
        modes[l + N, p] = F
    return modes


def _bessel_modes(Beam, Nmax, z=0, waist=None):
    """
    Scalar normalized Bessel modes of order -Nmax..Nmax, same maths as
    `modes.nbessel`. Shape (2*Nmax+1, Dy, Dx); `[i]` is order `i - Nmax`.

    J_|N|, its normalization and the z phase are computed once per |N| and
    shared by +N and -N, which differ only by the conjugate angular factor
    (e^{-i N phi}).
    """
    w0 = Beam.waist if waist is None else waist
    k = 2*np.pi/Beam.lamb
    x = np.asarray(Beam.x) - Beam.x0
    y = np.asarray(Beam.y) - Beam.y0
    r = np.sqrt(x**2 + y**2)
    eiphi = np.exp(1j*np.arctan2(y, x))                # e^{i phi}, one 2D exp in total

    modes = np.empty((2*Nmax + 1, Beam.Dy, Beam.Dx), dtype=complex)
    ang = np.ones_like(eiphi)                          # e^{i n phi}
    for n in range(Nmax + 1):
        kr = jn_zeros(n, 1)[0]/w0                      # first zero of J_n at r = waist
        J = jv(n, kr*r)
        J = J/np.sqrt(np.sum(J**2)*Beam.dx*Beam.dy)
        J = J*np.exp(1j*np.sqrt(k**2 - kr**2)*z)
        modes[Nmax + n] = J*np.conj(ang)               # order +n: e^{-i n phi}
        if n:
            modes[Nmax - n] = J*ang                    # order -n: e^{+i n phi}
        ang = ang*eiphi
    return modes


def _apply_polarization(modes, Beam, polarization, norm1=False):
    """
    Attach a polarization to scalar modes.

    Parameters
    ----------
    modes : ndarray, shape (*lead, Dy, Dx)
    polarization : array_like, "all" or None
        Jones vector (normalized as in `_pol_choice`), or "all" for every
        unit polarization e_p stacked along a new leading axis.
    norm1 : bool
        Divide by the global maximum |value| of the result (one scale).

    Returns
    -------
    ndarray, shape (*lead, pol, Dy, Dx), or (pol, *lead, pol, Dy, Dx) for "all".
    Zero polarization components are never written (np.zeros is lazy), so
    they cost almost no memory traffic.
    """
    allpol = isinstance(polarization, str) and polarization == "all"
    jones = (np.eye(Beam.pol, dtype=complex) if allpol
             else _pol_choice(Beam, polarization)[None])          # (J, pol)
    if norm1:
        modes = modes/(np.abs(modes).max()*np.abs(jones).max())
    lead, spatial = modes.shape[:-2], modes.shape[-2:]
    out = np.zeros(((Beam.pol,) if allpol else ()) + lead + (Beam.pol,) + spatial,
                   dtype=complex)
    for i, j in enumerate(jones):
        target = out[i] if allpol else out
        for c in np.flatnonzero(j):
            target[..., c, :, :] = modes if j[c] == 1 else modes*j[c]
    return out


def _project(Beam, modes, polarization):
    """
    Normalized complex overlap of `Beam.field` with every scalar mode times a
    polarization vector, without building the polarization-expanded basis:

        ov_k = sum_c conj(j_c) <mode_k, field_c> / sqrt(<mode_k, mode_k> <field, field>)

    which equals `tools.overlap(Beam, mode_k * j)` for unit-norm j.

    modes : ndarray, shape (*lead, Dy, Dx)
    Returns ndarray (*lead), or (pol, *lead) for polarization="all".
    """
    f = Beam.field.reshape(Beam.pol, -1)                          # (pol, S)
    flat = modes.reshape(-1, f.shape[1])                          # (K, S)
    inner = (flat @ f.conj().T).conj()                            # (K, pol): <mode_k, field_c>
    norm2 = np.einsum("ks,ks->k", flat.conj(), flat).real
    allpol = isinstance(polarization, str) and polarization == "all"
    jones = (np.eye(Beam.pol, dtype=complex) if allpol
             else _pol_choice(Beam, polarization)[None])          # (J, pol)
    num = inner @ jones.conj().T                                  # (K, J)
    ov = (num/np.sqrt(norm2[:, None]*np.vdot(f, f).real)).T       # (J, K)
    ov = ov.reshape((jones.shape[0],) + modes.shape[:-2])
    return ov if allpol else ov[0]


def _lp_modes(Beam, n_core, n_clad, kind="cos_sin", lmax=None, mmax=None, waist=None):
    """
    Scalar LP fiber modes of a step-index fiber (core radius `waist`,
    default `Beam.waist`), on the beam's current grid. Same maths as
    `modes.lp` (kind="cos_sin") and `modes.lp_hel` (kind="helical").

    Only guided modes are generated: for each l = 0, 1, ... the roots of the
    characteristic equation are found ONCE (`find_LP_roots`), instead of
    once per mode as `get_LP_params` does. Per (l, m) the radial profile
    (J_l inside the core, K_l outside) is computed once and shared by
    cos/sin (or +l/-l), and the angular factors cos(l phi), sin(l phi) come
    from powers of e^{i phi}, built by repeated multiplication.

    Returns
    -------
    modes : ndarray, shape (K, Dy, Dx)
    labels : list of tuples
        (l, m, "cos"|"sin") for kind="cos_sin"; (l, m) with signed l for
        kind="helical". `labels[i]` describes `modes[i]`, sorted by l, then m
        (then cos before sin).
    """
    if kind not in ("cos_sin", "helical"):
        raise ValueError(f'kind must be "cos_sin" or "helical", got {kind!r}.')
    a = Beam.waist if waist is None else waist
    if n_core <= n_clad:
        raise ValueError(f"n_core ({n_core}) must be greater than n_clad ({n_clad}) "
                         f"for the fiber to guide light at all.")
    V = v_number(n_core, n_clad, a, Beam.lamb)
    m_search = int(V/np.pi) + 2 if mmax is None else mmax

    # guided modes: (l, m, u, v), l >= 0 (cutoff grows with l, so stop at the first empty l)
    guided, l = [], 0
    while (lmax is None or l <= lmax) and m_search >= 1:
        us = find_LP_roots(V, l, m_search)
        if not us:
            break
        guided += [(l, m, u, np.sqrt(max(V**2 - u**2, 0.0))) for m, u in enumerate(us, 1)]
        l += 1

    # output ordering
    if kind == "cos_sin":
        labels = [(l, m, par) for l, m, _, _ in guided
                  for par in (("cos",) if l == 0 else ("cos", "sin"))]
    else:
        labels = sorted((s*l, m) for l, m, _, _ in guided
                        for s in ((1,) if l == 0 else (1, -1)))
        labels.sort(key=lambda t: (t[0], t[1]))
    index = {lab: i for i, lab in enumerate(labels)}

    x = np.asarray(Beam.x) - Beam.x0
    y = np.asarray(Beam.y) - Beam.y0
    r = np.sqrt(x**2 + y**2)                           # (Dy, Dx)
    inside = r <= a
    r_in, r_out = r[inside]/a, r[~inside]/a
    eiphi = np.exp(1j*np.arctan2(y, x))                # e^{i phi}, one 2D exp in total

    modes = np.zeros((len(labels), Beam.Dy, Beam.Dx), dtype=complex)
    ang = np.ones_like(eiphi)                          # e^{i l phi}
    cur_l = 0
    for l, m, u, v in guided:
        while cur_l < l:                               # l is non-decreasing
            ang = ang*eiphi
            cur_l += 1
        F = np.empty(r.shape)
        F[inside] = jv(l, u*r_in)
        F[~inside] = (jv(l, u)/kv(l, v))*kv(l, v*r_out)
        if kind == "cos_sin":
            modes[index[(l, m, "cos")]] = F*ang.real
            if l:
                modes[index[(l, m, "sin")]] = F*ang.imag
        else:
            if l == 0:
                modes[index[(0, m)]] = F/np.sqrt(2)    # as lp_hel(0, m)
            else:
                modes[index[(l, m)]] = F*ang/np.sqrt(2)
                modes[index[(-l, m)]] = F*np.conj(ang)/np.sqrt(2)
    return modes, labels


def herm(X, N):              #hermite polynomial
    """
    Evaluate the physicists' Hermite polynomial of order N.

    Parameters
    ----------
    X : array_like
        Points at which to evaluate the polynomial.
    N : int
        Polynomial order.

    Returns
    -------
    array_like
        `H_N(X)`, same shape as `X`.
    """
    HER = hermite(N)
    sn = HER(X)
    return sn

def laguerre(X, L, P):          #laguerre polynomial
    """
    Evaluate the generalized (associated) Laguerre polynomial.

    Parameters
    ----------
    X : array_like
        Points at which to evaluate the polynomial.
    L : int
        Passed as the `alpha` parameter of `scipy.special.genlaguerre`.
    P : int
        Passed as the degree `n` parameter of
        `scipy.special.genlaguerre`.

    Returns
    -------
    array_like
        `L_P^{(L)}(X)`, same shape as `X`.
    """
    LAG = genlaguerre(P, L)
    sn = LAG(X)
    return sn

def even_coeffs(p, q, kind):
    """
    Compute the eigenvalues and coefficient vectors of even Ince
    polynomials of order `p` (i.e. `C_p^m` for kind 'C', or the even-p
    'S' family), by solving the tridiagonal-like recurrence relation as
    an eigenvalue problem.

    Parameters
    ----------
    p : int
        Ince polynomial order. Must be even.
    q : float
        Ellipticity parameter of the Ince equation.
    kind : {'C', 'S'}
        Which family of Ince polynomials to build the recurrence
        matrix for ('C' for cosine-type, 'S' for sine-type).

    Returns
    -------
    eigvals_sorted : np.ndarray
        Eigenvalues, sorted in ascending order (for kind 'S', the
        zero eigenvalue -- corresponding to the trivial/degenerate
        solution -- is kept first, followed by the remaining
        eigenvalues sorted ascending).
    eigvecs_sorted : np.ndarray
        Matrix whose columns are the coefficient vectors `A_r`
        corresponding to each sorted eigenvalue, normalized so that
        the sum of each column's coefficients is positive.

    Raises
    ------
    ValueError
        If `p` is not even.
    """
    #Compute coefficients A_r of even Ince polynomials C_p^m.
    if p % 2 != 0:
        raise ValueError("p must be even for even coefs")

    N = p // 2 

    if kind =='C':
        M = np.zeros((N+1, N+1), dtype=float)
        # First equation
        M[0,0] = 0
        if N >= 1:
            M[0, 1] = (p/2 + 1) * q

        # Second equation
        if N >= 1:
            M[1, 0] = p * q
            M[1, 1] = 4
            if N >= 2:
                M[1, 2] = (p/2 + 2) * q

        # General recurrence
        for r in range(2,N):

            M[r, r-1]   = -(r -1 - p/2) * q
            M[r, r] = 4 * (r)**2
            M[r, r+1] = (p/2 + r + 1) * q
        # Last row
        if N >=2:
            M[N, N-1] = q
            M[N, N]   = 4 * (N)**2

    
    elif kind =='S':
        M = np.zeros((N+1, N+1), dtype=float)
        
        # First equation (r=1)
        if N >= 1:
            M[1, 1] = 4
        if N >= 2:
            M[1, 2] = (p/2 + 2) * q

        # General recurrence
        for r in range(2, N):
            M[r, r-1] = -(r - 1 - p/2) * q
            M[r, r] = 4 * (r)**2
            M[r, r+1] = (p/2 + r + 1) * q
        
        # Last row
        if N >= 2:
            M[N, N-1] = -(N - 1 - p/2) * q
            M[N, N] = 4 * (N)**2

    eigvals, eigvecs = np.linalg.eig(M)

    # Move the eigenvector with zero eigenvalue to the front (only for 'S' kind) and sort the rest.
    if kind == 'S':
        #find zero position
        zero_idx = np.argmin(np.abs(eigvals))
        
        mask = np.arange(len(eigvals)) != zero_idx
        
        non_zero_eigvals = eigvals[mask]
        non_zero_eigvecs = eigvecs[:, mask]
        
        #sort non-zero eigenvalues and eigenvectors
        sorted_idx = np.argsort(non_zero_eigvals)
        non_zero_eigvals_sorted = non_zero_eigvals[sorted_idx]
        non_zero_eigvecs_sorted = non_zero_eigvecs[:, sorted_idx]

        #combine zero eigenvalue and sorted non-zero ones
        eigvals_sorted = np.concatenate([[eigvals[zero_idx]], non_zero_eigvals_sorted])
        eigvecs_sorted = np.column_stack([eigvecs[:, zero_idx:zero_idx+1], non_zero_eigvecs_sorted])
    else:
        # For 'C' kind, just sort normally
        idx = np.argsort(eigvals)
        eigvals_sorted = eigvals[idx]
        eigvecs_sorted = eigvecs[:, idx]

    # Sign convention: ensure sum of coefficients is positive
    for i in range(eigvecs_sorted.shape[1]):
        if np.sum(eigvecs_sorted[:, i]) < 0:
            eigvecs_sorted[:, i] *= -1
        
    return eigvals_sorted, eigvecs_sorted


def odd_coeffs(p, q, kind):
    """
    Compute the eigenvalues and coefficient vectors of odd Ince
    polynomials of order `p` (i.e. `C_p^m`/`S_p^m` for odd p), by
    solving the corresponding recurrence relation as an eigenvalue
    problem.

    Parameters
    ----------
    p : int
        Ince polynomial order. Must be odd.
    q : float
        Ellipticity parameter of the Ince equation.
    kind : {'C', 'S'}
        Which family of Ince polynomials to build the recurrence
        matrix for ('C' for cosine-type, 'S' for sine-type).

    Returns
    -------
    eigvals_sorted : np.ndarray
        Eigenvalues, sorted in ascending order.
    eigvecs_sorted : np.ndarray
        Matrix whose columns are the coefficient vectors corresponding
        to each sorted eigenvalue, normalized so that the sum of each
        column's coefficients is positive.

    Raises
    ------
    ValueError
        If `p` is not odd.
    """
    
    if p % 2 != 1:
        raise ValueError("p must be odd for odd coefs")

    N = p // 2 
    M = np.zeros((N+1, N+1), dtype=float)

    if kind == 'C':
        # First equation
        M[0, 0] = q/2 * (p + 1) + 1
        if N >= 1:
            M[0, 1] = q/2 * (p + 3)

        # General recurrence (r >= 1)
        for r in range(1, N):
            M[r, r-1] = -q/2 * (2*r - p - 1)
            M[r, r]   = (2*r + 1)**2
            M[r, r+1] = q/2 * (p + 2*r + 3)
        # Last row
        if N >=1:
            M[N, N-1] = q   
            M[N, N]   = (2*N + 1)**2

    if kind == 'S':
        # First equation
        M[0, 0] = 1 - q/2 * (p + 1)
        if N >= 1:
            M[0, 1] = q/2 * (p + 3)

        # General recurrence (r >= 1)
        for r in range(1, N):
            M[r, r-1] = -q/2 * (2*r - p - 1)
            M[r, r]   = (2*r + 1)**2
            M[r, r+1] = q/2 * (p + 2*r + 3)
        # Last row
        if N >=1:
            M[N, N-1] = q   
            M[N, N]   = (2*N + 1)**2

    eigvals, eigvecs = np.linalg.eig(M)

    # Sort eigenvalues and eigenvectors
    idx = np.argsort(eigvals)
    eigvals_sorted = eigvals[idx]
    eigvecs_sorted = eigvecs[:, idx]

    # Sign convention: ensure sum of coefficients is positive
    for i in range(eigvecs_sorted.shape[1]):
        if np.sum(eigvecs_sorted[:, i]) < 0:
            eigvecs_sorted[:, i] *= -1

    return eigvals_sorted, eigvecs_sorted
    

def C_ince(xi, p, m, q):
    """
    Evaluate the even (cosine-type) Ince polynomial `C_p^m(xi, q)`.

    Parameters
    ----------
    xi : array_like
        Points at which to evaluate the polynomial.
    p : int
        Ince polynomial order (p >= 0).
    m : int
        Ince polynomial degree (0 <= m <= p), with `p - m` even.
    q : float
        Ellipticity parameter of the Ince equation.

    Returns
    -------
    array_like
        `C_p^m(xi, q)`, same shape as `xi`.

    Raises
    ------
    ValueError
        If `p`, `m` are out of range, or if `p - m` is odd (`C_ince`
        is only defined for even `p - m`).
    """
    # Compute even Ince polynomial C_p^m(xi, q)
    if p<0 or m < 0 or m > p:
        raise ValueError("invalid p,m")
    if p % 2 == 0 and m % 2 == 0:
        eigvals, eigvecs = even_coeffs(p, q, kind='C')
        idx = m // 2 
        A = eigvecs[:, idx]
        s = sum(A[r] * np.cos(2*r*xi) for r in range(len(A)))
        return s
    if p % 2 == 1 and m % 2 == 1:
        eigvals, eigvecs = odd_coeffs(p, q, kind='C')
        idx = m // 2
        B = eigvecs[:, idx]
        s = sum(B[r] * np.cos((2*r+1)*xi) for r in range(len(B)))
        return s
    else:
        raise ValueError("C_ince is only defined for even (p-m)")
    
def S_ince(xi, p, m, q):
    """
    Evaluate the odd (sine-type) Ince polynomial `S_p^m(xi, q)`.

    Parameters
    ----------
    xi : array_like
        Points at which to evaluate the polynomial.
    p : int
        Ince polynomial order (p >= 0).
    m : int
        Ince polynomial degree (0 <= m <= p), with `p - m` even.
    q : float
        Ellipticity parameter of the Ince equation.

    Returns
    -------
    array_like
        `S_p^m(xi, q)`, same shape as `xi`.

    Raises
    ------
    ValueError
        If `p`, `m` are out of range, or if `p - m` is odd (`S_ince`
        is only defined for even `p - m`).
    """
    # Compute odd Ince polynomial S_p^m(xi, q)
    if p<0 or m < 0 or m > p:
        raise ValueError("invalid p,m")
    if p % 2 == 0 and m % 2 == 0:
        eigvals, eigvecs = even_coeffs(p, q, kind='S')
        idx = m // 2
        A = eigvecs[:, idx]
        s = sum(A[r] * np.sin(2*r*xi) for r in range(1,len(A)))
        return s
    if p % 2 == 1 and m % 2 == 1:
        eigvals, eigvecs = odd_coeffs(p, q, kind='S')
        idx = (m-1) // 2
        B = eigvecs[:, idx]
        s = sum(B[r] * np.sin((2*r+1)*xi) for r in range(len(B)))
        return s
    else:
        raise ValueError("S_ince is only defined for even (p-m)")
    

def cartesian_to_elliptic(x, y, q, w0, z, lamb):
    """
    Convert Cartesian coordinates (x, y) to elliptic coordinates
    (xi, eta), for an elliptic coordinate system whose foci scale with
    the beam's waist as it propagates (used for Ince-Gaussian modes).

    Parameters
    ----------
    x, y : array_like
        Cartesian coordinates.
    q : float
        Ellipticity parameter.
    w0 : float
        Beam waist at `z = 0`.
    z : float
        Propagation distance, used (with `lamb`) to compute the local
        beam width `w` and scale the focal distance `f` accordingly.
    lamb : float
        Wavelength.

    Returns
    -------
    xi, eta : array_like
        Elliptic radial coordinate `xi` (>= 0) and angular coordinate
        `eta`, same shape as `x`/`y`.
    """
    #Convert Cartesian (x,y) to elliptic coordinates (xi, eta) with elipticity q.

    f0 = w0*np.sqrt(q/2)
    w = w0 * np.sqrt(1 + (z * lamb / (np.pi * w0**2))**2)
    f = f0*w/w0
    r_plus  = np.sqrt((x + f)**2 + y**2)
    r_minus = np.sqrt((x - f)**2 + y**2)

    xi  = np.arccosh((r_plus + r_minus) / (2*f))
    eta = np.sign(y)*np.arccos((r_plus - r_minus) / (2*f))

    return xi, eta

def elliptic_to_cartesian(xi, eta, q, w0, z, lamb):
    """
    Convert elliptic coordinates (xi, eta) to Cartesian coordinates
    (x, y); the inverse of `cartesian_to_elliptic`.

    Parameters
    ----------
    xi : array_like
        Elliptic radial coordinate.
    eta : array_like
        Elliptic angular coordinate.
    q : float
        Ellipticity parameter.
    w0 : float
        Beam waist at `z = 0`.
    z : float
        Propagation distance, used (with `lamb`) to compute the local
        beam width `w` and scale the focal distance `f` accordingly.
    lamb : float
        Wavelength.

    Returns
    -------
    x, y : array_like
        Cartesian coordinates, same shape as `xi`/`eta`.
    """
    #Convert elliptic coordinates (xi, eta) to Cartesian (x,y) with elipticity q.
    f0 = w0*np.sqrt(q/2)
    w = w0 * np.sqrt(1 + (z * lamb / (np.pi * w0**2))**2)
    f = f0*w/w0
    x = f * np.cosh(xi) * np.cos(eta)
    y = f * np.sinh(xi) * np.sin(eta)
    return x, y







#utils for fiber modes

def v_number(n_core, n_clad, a, lamb):
    """
    Compute the normalized frequency (V-number) of a step-index fiber.

    Parameters
    ----------
    n_core : float
        Core refractive index.
    n_clad : float
        Cladding refractive index.
    a : float
        Core radius.
    lamb : float
        Wavelength (same length units as `a`).

    Returns
    -------
    float
        `V = (2*pi*a/lamb) * sqrt(n_core**2 - n_clad**2)`.
    """
    return (2 * np.pi * a / lamb) * np.sqrt(n_core**2 - n_clad**2)
 
 
def characteristic_eq(u, V, l):
    """
    Evaluate the LP-mode characteristic (eigenvalue) equation for a
    step-index fiber, whose roots `u` give the guided LP_l,m modes.

    Parameters
    ----------
    u : array_like
        Trial value(s) of the normalized transverse core wavenumber.
    V : float
        Fiber V-number (see `v_number`).
    l : int
        Azimuthal mode order.

    Returns
    -------
    array_like
        The characteristic function
        ``u * J_{l+1}(u)/J_l(u) - v * K_{l+1}(v)/K_l(v)``, where
        `v = sqrt(V**2 - u**2)`. Guided LP_l,m modes correspond to the
        zeros of this function in `u in (0, V)`.
    """
    v = np.sqrt(V**2 - u**2)
    return u * jv(l + 1, u) / jv(l, u) - v * kv(l + 1, v) / kv(l, v)
 
 
def _pole_positions(V, l):
    """
    Find the poles of `characteristic_eq` for azimuthal order `l` within
    `(0, V)` -- these are the zeros of `J_l`, which bracket the roots of
    the characteristic equation and are used to split the search
    interval in `find_LP_roots`.

    Parameters
    ----------
    V : float
        Fiber V-number.
    l : int
        Azimuthal mode order.

    Returns
    -------
    np.ndarray
        Zeros of the Bessel function `J_l` that are less than `V`.
        Internally searches an increasing number of zeros until enough
        are found (or a safety cap is hit).
    """
    n = 10
    while True:
        zeros = jn_zeros(l, n)
        if zeros[-1] > V or n > 5000:
            return zeros[zeros < V]
        n += 10

def find_LP_roots(V, l, m_max=6, n_samples=400):
    """Find up to m_max roots u (i.e. LP_l,1 ... LP_l,m_max) for azimuthal order l."""
    poles = _pole_positions(V, l)
    edges = np.concatenate(([0.0], poles, [V]))
    roots = []
    eps = 1e-8
    for i in range(len(edges) - 1):
        lo, hi = edges[i] + eps, edges[i + 1] - eps
        if hi <= lo:
            continue
        us = np.linspace(lo, hi, n_samples)
        fs = characteristic_eq(us, V, l)
        for j in range(len(us) - 1):
            if np.isnan(fs[j]) or np.isnan(fs[j + 1]):
                continue
            if fs[j] == 0:
                roots.append(us[j])
            elif fs[j] * fs[j + 1] < 0:
                try:
                    r = brentq(characteristic_eq, us[j], us[j + 1], args=(V, l))
                    roots.append(r)
                except (ValueError, RuntimeError):
                    pass
        if len(roots) >= m_max:
            break
    return roots[:m_max]

def effective_index(u, V, n_core, n_clad):
    """n_eff via normalized propagation constant b = (V^2-u^2)/V^2? use standard: n_eff^2 = n_clad^2 + (v/V)^2*(n_core^2-n_clad^2)"""
    v = np.sqrt(max(V**2 - u**2, 0.0))
    b = (v / V) ** 2
    return np.sqrt(n_clad**2 + b * (n_core**2 - n_clad**2))

def lp_cutoff_V(l, m):
    """Cutoff V-number for LP_lm: the m-th zero of J_{l-1} (l>0), or the
    (m-1)-th zero of J_1 for l=0 (LP01 itself has no cutoff, V_c=0)."""
    if l < 0 or m < 1:
        raise ValueError(f"l must be >= 0 and m must be >= 1 (got l={l}, m={m}).")
    if l == 0:
        if m == 1:
            return 0.0
        return jn_zeros(1, m - 1)[-1]
    return jn_zeros(l - 1, m)[-1]


def find_all_LP_modes(V, l_max=4, m_max=4):
    """Return dict {(l, m): (u, v)} for all supported LP_lm modes."""
    modes = {}
    for l in range(l_max + 1):
        us = find_LP_roots(V, l, m_max=m_max)
        if not us and l > 0:
            # no modes at this l -> higher l will have even fewer, stop scanning
            continue
        for m, u in enumerate(us, start=1):
            v = np.sqrt(max(V**2 - u**2, 0.0))
            modes[(l, m)] = (u, v)
    return modes

def get_LP_params(l, m, n_core, n_clad, a, lamb):
    """
    Return the (u, v, n_eff, ...) parameters of a single LP_lm mode.
 
    Raises ValueError, with an explanation, if:
      - l, m are not valid integers (l >= 0, m >= 1)
      - n_core <= n_clad (no guiding at all)
      - the fiber's V-number does not exceed the cutoff V-number for LP_lm
        (i.e. this mode is not supported by this fiber at this wavelength)
    """
    if not float(l).is_integer() or l < 0:
        raise ValueError(f"l must be a non-negative integer, got l={l}.")
    if not float(m).is_integer() or m < 1:
        raise ValueError(f"m must be a positive integer (m >= 1), got m={m}.")
    l, m = int(l), int(m)
 
    if n_core <= n_clad:
        raise ValueError(
            f"n_core ({n_core}) must be greater than n_clad ({n_clad}) for the "
            f"fiber to guide light at all; no LP modes exist."
        )
 
    V = v_number(n_core, n_clad, a, lamb)
    Vc = lp_cutoff_V(l, m)
 
    if V <= Vc:
        raise ValueError(
            f"LP{l}{m} does not exist for this fiber: V = {V:.4f}, but LP{l}{m} "
            f"only propagates once V > {Vc:.4f} (cutoff = the {m}-th zero of the "
            f"Bessel function J_{l-1}). To support LP{l}{m} you need to raise V, "
            f"e.g. increase the core radius, increase (n_core - n_clad), or "
            f"decrease the wavelength -- or choose a lower l and/or m."
        )
 
    us = find_LP_roots(V, l, m_max=m)
    if len(us) < m:
        raise ValueError(
            f"LP{l}{m} could not be located numerically even though V={V:.4f} "
            f"exceeds its cutoff {Vc:.4f} (only {len(us)} root(s) found for "
            f"l={l}). Try increasing n_samples in find_LP_roots."
        )
 
    u = us[m - 1]
    v = np.sqrt(max(V**2 - u**2, 0.0))
    n_eff = effective_index(u, V, n_core, n_clad)
    return {"l": l, "m": m, "u": u, "v": v, "V": V, "V_cutoff": Vc, "n_eff": n_eff}


#utils for holograms

def inv_sinc(A, n=10000):
    """
    Numerically invert the normalized sinc function on its first
    monotonic branch, `sinc(x/pi)` for `x` in `[0, pi]`.

    Parameters
    ----------
    A : array_like
        Value(s) of `sinc(x/pi)` to invert; expected to lie within the
        range of `sinc` over `x in [0, pi]` (i.e. `[sinc(1), 1]`, since
        `sinc` is decreasing there).
    n : int, optional
        Number of samples used to tabulate `sinc` before interpolating
        its inverse. Defaults to 10000.

    Returns
    -------
    array_like
        `x` such that `sinc(x/pi) ~= A`, found by linear interpolation
        on a tabulated grid.
    """
    #invert function sinc
    x = np.linspace(0, np.pi, n)
    y = np.sinc(x/np.pi)

    return np.interp(A, y[::-1], x[::-1])

def inv_J0(A, n=10000):
    """
    Numerically invert the Bessel function `J0` on its first monotonic
    branch, `x in [0, j01]` where `j01` is the first zero of `J0`.

    Parameters
    ----------
    A : array_like
        Value(s) of `J0(x)` to invert; expected to lie within
        `[J0(j01), J0(0)] = [0, 1]`.
    n : int, optional
        Number of samples used to tabulate `J0` before interpolating
        its inverse. Defaults to 10000.

    Returns
    -------
    array_like
        `x` such that `J0(x) ~= A`, found by linear interpolation on a
        tabulated grid over `[0, j01]`.
    """
    #invert bessel function J0
    j01 = 2.404825557695773
    x = np.linspace(0.0, j01, n)
    y = j0(x)  

    return np.interp(A, y[::-1], x[::-1])


def inv_J1(A, a=None, n=10000):
    """
    Numerically invert the Bessel function `J1` on its first monotonic
    branch, `x in [0, x1_max]` where `x1_max` is the location of `J1`'s
    first maximum.

    Parameters
    ----------
    A : array_like
        Normalized value(s) to invert; internally clipped to `[0, 1]`
        and scaled by `a` before inversion, so the effective target is
        `a * A`.
    a : float, optional
        Scale factor applied to `A`. Defaults to `J1(x1_max)` (i.e.
        `J1`'s maximum value), so that `A = 1` maps to the peak.
    n : int, optional
        Number of samples used to tabulate `J1` before interpolating
        its inverse. Defaults to 10000.

    Returns
    -------
    array_like
        `x` such that `J1(x) ~= a * A`, found by linear interpolation
        on a tabulated grid over `[0, x1_max]`.
    """
    #invert bessel function J1
    x1_max = 1.8411837813406593
    if a is None:
        a = j1(x1_max)  
    A = np.clip(A, 0.0, 1.0)
    x = np.linspace(0.0, x1_max, n)
    y = j1(x) 

    return np.interp(a * A, y, x)



#utils for aberration correction

def radial_poly(n, m, r):
    """
    Evaluate the Zernike radial polynomial `R_n^m(r)`.

    Parameters
    ----------
    n : int
        Radial order.
    m : int
        Absolute value of the azimuthal frequency (0 <= m <= n),
        with `n - m` even.
    r : array_like
        Normalized radial coordinate(s) at which to evaluate the
        polynomial.

    Returns
    -------
    array_like
        `R_n^m(r)`, same shape as `r`.

    Raises
    ------
    ValueError
        If `n - m` is odd (the Zernike polynomial is then identically
        zero) or if `n`, `m` are otherwise invalid (`m > n`).
    """
    s = 0
    if (n - m) % 2 == 0 and m <= n:
        for k in range((n - m) // 2 + 1):
            s += (-1)**k * math.factorial(n-k) / (math.factorial(k) * math.factorial((n + m) // 2 - k) 
                                                     * math.factorial((n - m) // 2 - k))* r**(n - 2*k)
    elif (n - m) % 2 == 1 and m <= n:
        raise ValueError("Warning: (n - m) is odd, Zernike Polynomial is zero.")
    else:
        raise ValueError("Invalid n and m values for Zernike polynomials.")
    return s 

def zernike(n, m, r, phi):
    """
    Evaluate the (n, m) Zernike polynomial in polar coordinates.

    Parameters
    ----------
    n : int
        Radial order.
    m : int
        Signed azimuthal frequency. `m >= 0` selects the cosine
        ("even") term; `m < 0` selects the sine ("odd") term (using
        `|m|` for the radial part).
    r : array_like
        Normalized radial coordinate(s).
    phi : array_like
        Azimuthal angle(s), in radians.

    Returns
    -------
    array_like
        `R_n^{|m|}(r) * cos(m*phi)` if `m >= 0`, else
        `R_n^{|m|}(r) * sin(|m|*phi)`.
    """
    if m >= 0:
        return radial_poly(n, m, r) * np.cos(m*phi)
    else:
        return radial_poly(n, -m, r) * np.sin(-m*phi)
    
def zernikes_phase(beam, coefs, strengths,):
    """
    Build a complex phase-only transmittance from a weighted sum of
    Zernike polynomials, evaluated on `beam`'s own grid (normalized by
    its waist).

    Parameters
    ----------
    beam : object
        Beam instance supplying the coordinate grids `beam.x`,
        `beam.y` and the normalization radius `beam.waist`.
    coefs : array_like
        Array of shape (N, 2), where each row `(n, m)` selects one
        Zernike term (radial order `n`, signed azimuthal frequency
        `m`).
    strengths : array_like
        Length-N array of coefficient strengths, one per row of
        `coefs`.

    Returns
    -------
    np.ndarray
        Complex array `exp(1j * phase)`, where
        `phase = sum(strength * zernike(n, m, r, phi))` over all
        `(n, m, strength)` triples, `r = sqrt(x**2+y**2)/beam.waist`
        and `phi = arctan2(y, x)`.

    Raises
    ------
    ValueError
        If `coefs` does not have shape (N, 2), or if `coefs` and
        `strengths` have different lengths.
    """

    coefs = np.asarray(coefs, dtype=int)
    strengths = np.asarray(strengths, dtype=float)

    if coefs.ndim != 2 or coefs.shape[1] != 2:
        raise ValueError("coefs must have shape (N, 2), containing (n, m).")

    if len(coefs) != len(strengths):
        raise ValueError("coefs and strengths must have the same length.")

    r = np.sqrt(beam.x**2 + beam.y**2) / beam.waist
    phi = np.arctan2(beam.y, beam.x)

    phase = np.zeros_like(r, dtype=float)

    for (n, m), strength in zip(coefs, strengths):
        phase += strength * zernike(n, m, r, phi)
    return np.exp(1j * phase)


#builder util
def _build_from_coefs_and_basis(Beam, coefs, basis, pol_index=None):
    """
    Reconstruct a field as a weighted sum of basis modes.

    Parameters
    ----------
    Beam : object
        Beam instance whose `.field` will be overwritten.
    coefs : np.ndarray
        Complex coefficients. Their shape must match the leading axes of
        `basis`: (N+1, N+1) for a basis of shape (N+1, N+1, [pol,] Dy, Dx),
        or (pol, N+1, N+1) for a basis built with polarization="all", of
        shape (pol, N+1, N+1, pol, Dy, Dx).
    basis : np.ndarray
        Basis modes; trailing axes are (Dy, Dx) or (pol, Dy, Dx), with
        pol equal to the number of components of `Beam.field`.
    pol_index : int or None, optional
        If None, the whole reconstructed field is written (a field without
        polarization axis is copied into every component). If an int, only
        that component is written (taken from the basis' polarization axis
        when it has one).

    Returns
    -------
    Beam
        Beam with the reconstructed field.
    """
    coefs = np.asarray(coefs)
    k = coefs.ndim

    if basis.shape[:k] != coefs.shape:
        raise ValueError(
            f"coefs shape {coefs.shape} does not match the leading axes "
            f"of basis {basis.shape}."
        )
    
    field = np.tensordot(coefs, basis, axes=k)
    target = Beam.field                         

    if field.ndim == 3:
        if target.ndim == 3 and field.shape[0] != target.shape[0]:
            raise ValueError(
                f"basis has {field.shape[0]} polarization components, "
                f"but Beam.field has {target.shape[0]}."
            )
        if pol_index is None:
            target[...] = field
        else:
            target[pol_index] = field[pol_index]

    elif field.ndim == 2:
        if pol_index is None:
            target[...] = field          
        else:
            target[pol_index] = field

    else:
        raise ValueError(f"Unexpected field dimensions: {field.shape}")

    return Beam
"""Conditional numerical certificate for positive bounded DFT gain directions.

Input: group energies b_g of a unit Y, dot products c_g with a unit X, and
group energies xE_g of unit X in the same orthogonal partition. This solver
requires reference X statistics. It is not an inverse model or hearing metric,
and numerical tolerances are not formal interval arithmetic.
"""
from __future__ import annotations
import math
import numpy as np

TAU = 1e-9
CERT_TOL = 1e-10
E_PARITY_PP = 1e-6
MAX_INTERVAL_PP = 1e-4


def bounded_cone(b, c, xE, L_db, expected_cosine=None):
    """Conditional interval for min E, with 60 bisections and active-root polish.

    All arrays represent the same complete orthogonal component partition.
    b,xE must each sum to 1 within 1e-10; c is a real cross-term. The tiny
    normalization deviations are renormalized consistently. b==0 gives no
    direction and needs exactly zero c; its xE remains in the residual.
    The gain constraint is l*t <= a_i <= u*t, t>=0, with l=10^(-L/20),
    u=10^(L/20). t is an arbitrary shared relative scale, not native gain.
    A zero projection gives only a bound; E_exact is always None in that case.
    """
    b,c,xE=map(lambda q:np.asarray(q,dtype=np.float64),(b,c,xE))
    if (b.ndim!=1 or b.shape!=c.shape or b.shape!=xE.shape or not len(b) or
            any(not np.isfinite(q).all() for q in (b,c,xE)) or
            np.any(b<0) or np.any(xE<0) or not np.isfinite(L_db) or
            not 0<=L_db<=120):
        raise ValueError("finite normalized orthogonal-group statistics required")
    sb=float(b.sum());sx=float(xE.sum());cs=float(c.sum())
    if abs(sb-1)>CERT_TOL or abs(sx-1)>CERT_TOL:
        raise ValueError("group energies do not normalize to one")
    if expected_cosine is not None and (not np.isfinite(expected_cosine) or
            abs(cs-float(expected_cosine))>CERT_TOL):
        raise ValueError("cross-term sum differs from supplied baseline cosine")
    if np.any(c[b==0]!=0):
        raise ValueError("zero-energy direction has nonzero cross-term")
    b=b/sb;c=c/math.sqrt(sb*sx);xE=xE/sx
    support=b>0
    orphan=float(xE[~support].sum())
    b,c,xE=b[support],c[support],xE[support]
    cross=(c/b)*c
    orth=xE-cross
    if not np.isfinite(cross).all() or float(np.maximum(-orth,0).sum())>CERT_TOL:
        raise ValueError("group statistics violate Cauchy energy bound")
    orth_energy=orphan+float(np.maximum(orth,0).sum())
    ratio=c/b
    if not np.isfinite(ratio).all():
        raise ValueError("unrepresentable normalized cross-term")
    l=10**(-L_db/20);u=10**(L_db/20)
    sum_b=float(b.sum())
    t_max=1/(l*math.sqrt(sum_b))

    def gains(t):
        return np.clip(ratio,l*t,u*t)

    def derivative(t):
        a=gains(t)
        q=b*a-c
        low=ratio<l*t
        high=ratio>u*t
        return float(l*q[low].sum()+u*q[high].sum())

    def residual_energy(a):
        # Stable nonnegative decomposition, including unsupported X energy.
        return orth_energy+float(np.dot(b,(a-ratio)**2))

    def directional_E(a):
        pnorm=math.sqrt(float(np.dot(b,a*a)))
        if pnorm<=0:
            raise ValueError("zero output direction")
        return 100*math.sqrt(residual_energy(a/pnorm))

    identity_E=directional_E(np.ones_like(b))
    d0=derivative(0.)
    if derivative(t_max)<-CERT_TOL:
        raise ArithmeticError("convex root is not bracketed")
    if d0>=0:
        # Exact zero-projection case: mathematically rho*<=0. The best
        # nonzero normalized direction may correlate strictly negatively.
        # Identity supplies a feasible upper bound, not the exact optimum.
        a=np.zeros_like(b)
        q=c
        M=float(u*np.maximum(q,0).sum()+l*np.minimum(q,0).sum())
        cos_ub=min(1.,TAU+max(0.,M+TAU)/(l*math.sqrt(sum_b)))
        e_low=100*math.sqrt(max(0.,2-2*cos_ub))
        return dict(status="P0_BOUND_ONLY",E_lower=e_low,
                    E_feasible_upper=identity_E,E_exact=None,
                    identity_E=identity_E,projection_norm=0.,
                    polar=M,gain_ratio=None,L_db=float(L_db),
                    ratio_cap=u/l)
    lo,hi=0.,t_max
    for _ in range(60):
        mid=(lo+hi)/2
        if derivative(mid)<0:
            lo=mid
        else:
            hi=mid
    t=(lo+hi)/2
    # Within a fixed active set the derivative is an affine function of t.
    low=ratio<l*t;high=ratio>u*t
    A=float(l*l*b[low].sum()+u*u*b[high].sum())
    B=float(l*c[low].sum()+u*c[high].sum())
    if A>0:
        polished=B/A
        if lo-CERT_TOL<=polished<=hi+CERT_TOL:
            t=min(t_max,max(0.,polished))
    a=gains(t)
    q=c-b*a
    pnorm=math.sqrt(float(np.dot(b,a*a)))
    if pnorm<=0:
        raise ArithmeticError("nonzero projection expected")
    polar=float(u*np.maximum(q,0).sum()+l*np.minimum(q,0).sum())
    orthogonality=float(np.dot(a,q))
    primal=float(max(0.,np.max(l*t-a),np.max(a-u*t)))
    gain_ratio=float(a.max()/a.min())
    residual=residual_energy(a)
    E_feasible=directional_E(a)
    E_stable=100*math.sqrt(max(0.,2*residual/(1+pnorm)))
    cos_ub=min(1.,pnorm+TAU+max(0.,polar+TAU)/(l*math.sqrt(sum_b)))
    E_lower=100*math.sqrt(max(0.,2-2*cos_ub))
    width=E_feasible-E_lower
    root_derivative=derivative(t)
    ok=(primal<=CERT_TOL and polar<=CERT_TOL and
        abs(orthogonality)<=CERT_TOL and abs(root_derivative)<=CERT_TOL and
        pnorm<=1+CERT_TOL and gain_ratio<=u/l*(1+CERT_TOL) and
        abs(E_stable-E_feasible)<=E_PARITY_PP and
        0<=width<=MAX_INTERVAL_PP and E_feasible<=identity_E+E_PARITY_PP)
    return dict(status="CERTIFIED_NUMERIC_INTERVAL" if ok else "HOLD_NUMERIC_CERTIFICATE",
                E_lower=E_lower,E_feasible_upper=E_feasible,
                E_stable=E_stable,interval_width=width,identity_E=identity_E,
                projection_norm=pnorm,projection_residual_energy=residual,
                polar=polar,orthogonality=orthogonality,primal_violation=primal,
                derivative=root_derivative,gain_ratio=gain_ratio,L_db=float(L_db),
                ratio_cap=u/l)

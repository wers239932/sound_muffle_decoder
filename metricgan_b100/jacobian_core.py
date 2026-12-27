"""One bounded full-Jacobian waveform-shape residual step of frozen MetricGAN+."""
import numpy as np,torch
from metricgan_shape_core import rms,unit
TAUS=(.04,.10,.18)
LAMBDA=.05
def unit_tensor(x):return x/torch.sqrt(x.square().mean().clamp_min(1e-20))
def native_shape(n,u,a):return unit(n.fwd(np.asarray(u,dtype='d')*a)[0])
def forward_tensor(n,u,a):
    # Entire input-dependent network, not a frozen mask. In native raw resynthesis, phase is
    # Z/|Z|; at exact-zero bins use the existing differentiable clamp to avoid undefined angle.
    Z=n.ta(u*a);M=n.mk(Z);out=n.raw(Z,M,len(u),grad=True)
    return unit_tensor(out)
def direction(n,u,a,y,check=False):
    """Compute VJP and directional JVP, not dense J (waves are length 64k)."""
    assert np.isfinite(a) and a>1e-9
    u=unit(u);target=unit(y)
    t=torch.as_tensor(u,dtype=torch.float32).requires_grad_(True);Y=torch.as_tensor(target,dtype=torch.float32)
    def F(w):return forward_tensor(n,w,a)
    with torch.backends.mkldnn.flags(enabled=False):
        f=F(t);R=f-Y;loss=.5*R.square().mean();g,=torch.autograd.grad(loss,t)
        if not torch.isfinite(g).all():raise RuntimeError('nonfinite full VJP')
        # Remove motion along the unobservable/held amplitude radial direction.
        dd=g-t.detach()*(torch.dot(t.detach(),g)/torch.dot(t.detach(),t.detach()))
        q=dd.norm()
        if float(q)<1e-14:
            return dict(v=np.zeros_like(u),predicted_step=0.,base=float((f.detach()-Y).square().mean().sqrt()),jvp_method='zero_VJP',native_error=0.,adjoint_err=0.,fd_relative=None)
        v=(-dd*torch.linalg.norm(t.detach())/q).detach()
        mode='autograd_full_JVP'
        try:
            _,jv=torch.autograd.functional.jvp(F,(t.detach(),),(v,),create_graph=False,strict=False)
            if not torch.isfinite(jv).all():raise RuntimeError('nonfinite JVP')
        except (RuntimeError,NotImplementedError) as e:
            # VJP exact; this directional secant includes mask response but is labelled.
            mode='central_secant_JVP_fallback'
            with torch.no_grad():jv=(F(t.detach()+.001*v)-F(t.detach()-.001*v))/.002
            if not torch.isfinite(jv).all():raise RuntimeError('nonfinite fallback JVP') from e
        rr=R.detach();a0=float(torch.dot(g,v));a1=float((rr*jv).mean())
        adj=abs(a0-a1)/max(abs(a0),abs(a1),1e-10)
        if adj>.075:raise RuntimeError(f'VJP/JVP adjoint mismatch {adj:.4g}, method {mode}')
        fd=None
        if check:
            with torch.no_grad():w=(F(t.detach()+.0001*v)-F(t.detach()-.0001*v))/.0002
            fd=float(torch.linalg.norm(w-jv)/torch.linalg.norm(jv).clamp_min(1e-9))
            if fd>.12:raise RuntimeError(f'JVP/secant check mismatch {fd:.4g}')
        den=float(jv.square().mean()+LAMBDA*rr.square().mean());size=max(0.,-a1/max(den,1e-14))
        f0=f.detach().numpy().astype('d');V=v.numpy().astype('d')
    native_error=rms(f0-native_shape(n,u,a))
    if native_error>1e-3:raise RuntimeError(f'differentiable forward is not native-like: RMS {native_error}')
    return dict(v=V,predicted_step=size,base=rms(f0-target),jvp_method=mode,native_error=native_error,adjoint_err=adj,fd_relative=fd)
def accept_candidate(n,u,target,a,delta):
    """Accept one full/tiny step only if actual normalized forward residual falls."""
    e=rms(native_shape(n,u,a)-target)
    for k in (1.,.5):
        z=unit(u+k*delta);err=rms(native_shape(n,z,a)-target)
        if err<e-1e-7:return z,True,err,k
    return u.copy(),False,e,0.
def full_candidate(n,u,y,a,d,tau):
    target=unit(y);s=min(tau,d['predicted_step'])
    if s<=0:return unit(u),False,rms(native_shape(n,u,a)-target),0.
    z,ok,e,k=accept_candidate(n,unit(u),target,a,s*d['v']);return z,ok,e,k*s
def diagonal_candidate(n,u,y,a,cap=None):
    # Same single existing diagonal update as B94; optionally cap identical trust radius
    # and require exact native re-render improvement; not an oracle mask.
    u=unit(u);target=unit(y);p=u*a;Z=n.A(p);M=n.mask_wave(p);mag=np.abs(Z);eff=np.expm1(M*np.log1p(mag))/np.maximum(mag,1e-12)
    raw=n.S(eff*Z,len(p));s=max(1e-7,np.dot(raw,target)/max(np.dot(target,target),1e-14));residual=n.A(s*target-raw);step=n.S((eff/(eff*eff+.035))*residual,len(p))
    z=unit(.82*(p+.7*step)+.18*p);delta=z-u
    if cap is None:return z,True,rms(native_shape(n,z,a)-target),rms(delta)
    d=delta*min(1.,cap/max(rms(delta),1e-12))
    v,ok,e,k=accept_candidate(n,u,target,a,d);return v,ok,e,k*rms(d)

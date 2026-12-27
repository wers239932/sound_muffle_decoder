"""Synthetic nonmusical loss/closure/gate tests only; no actual data or optimizer."""
import unittest,math,os
import numpy as np
import torch as t
import b19b as B
C=B.C
class Tests(unittest.TestCase):
    def test_exact_closure(self):
        rng=np.random.default_rng(19);s=rng.normal(0,.01,C.LENGTH).astype(np.float32);n=rng.normal(0,.003,C.LENGTH).astype(np.float32);D=lambda z:(z*.8).astype(np.float32);x=D(s+n);ds=D(s);e=x[C.TARGET]-ds[C.TARGET];m={'group':'repeat','sha':C.bsha(x)};q=dict(index=0,group='repeat',X_sha256=m['sha'],DS_sha256=C.bsha(ds),E_sha256=C.bsha(e));self.assertTrue(np.array_equal(B.make_minus(D,x,s,n,e,m,q,0),ds))
        with self.assertRaisesRegex(ValueError,'full 4s'):B.make_minus(lambda z:(D(z)+1e-7).astype(np.float32),x,s,n,e,m,q,0)
        with self.assertRaisesRegex(ValueError,'E closure'):B.make_minus(D,x.copy()+1e-7,s,n,e,m,q,0)
    def test_clean_closure(self):
        s=np.ones(C.LENGTH,np.float32)*.02;x=s.copy();n=np.zeros_like(s);e=np.zeros(16000,np.float32);m={'group':'clean','sha':C.bsha(x)};q=dict(index=0,group='clean',X_sha256=m['sha'],DS_sha256=C.bsha(s),E_sha256=C.bsha(e));self.assertTrue(np.array_equal(B.make_minus(lambda z:z.copy(),x,s,n,e,m,q,0),s));n[1]=1e-8
        with self.assertRaisesRegex(ValueError,'clean null'):B.make_minus(lambda z:z.copy(),x,s,n,e,m,q,0)
    def test_loss_exact_and_nonclean_mask(self):
        r=.024;y=t.zeros((4,640),dtype=t.float64);y[0,:]=r*.2;y[1,:]=r*.7;y[2,:]=r*.5;y[3,:]=r*100;y.requires_grad_();e=t.zeros((2,640),dtype=t.float64);mask=t.tensor([True,False]);p,n,w,k=B.loss_terms(t,y,e,mask,r);self.assertAlmostEqual(float(p.detach()),(.5*.2**2+.5*.7**2)/2,places=12);self.assertAlmostEqual(float(w.detach()),.5*.5**2,places=12);pk=(math.sqrt((r*.5)**2+1e-12)-1e-6)/r;self.assertAlmostEqual(float(k.detach()),.5*pk**2,places=11);self.assertAlmostEqual(float(n.detach()),.5*(float(w.detach())+float(k.detach())),places=12)
        ga=t.autograd.grad(p+0*n,y,retain_graph=True)[0];gb=t.autograd.grad(p+n,y)[0];self.assertTrue(t.equal(ga[:2],gb[:2]) and t.count_nonzero(ga[2:]).item()==0 and t.count_nonzero(gb[2]).item()>0 and t.count_nonzero(gb[3]).item()==0)
    def test_peak_detects_local_burst(self):
        y=t.zeros((2,960));y[1,320:640]=.1;y.requires_grad_();p,n,w,k=B.loss_terms(t,y,t.zeros((1,960)),t.tensor([True]),.1);self.assertGreater(float(k.detach()),float(w.detach()));g=t.autograd.grad(n,y)[0];self.assertTrue(t.isfinite(g).all().item() and g.abs().sum().item()>0)
    def test_zero_and_allclean(self):
        y=t.zeros((2,640),requires_grad=True);e=t.zeros((1,640));p,n,w,k=B.loss_terms(t,y,e,t.tensor([True]),.1);self.assertEqual(float(n.detach()),0.);g=t.autograd.grad(p+n,y)[0];self.assertTrue(t.isfinite(g).all().item() and t.count_nonzero(g).item()==0);y2=t.ones((2,640),requires_grad=True);p,n,w,k=B.loss_terms(t,y2,e,t.tensor([False]),.1);self.assertEqual(float(n.detach()),0.);g=t.autograd.grad(n,y2)[0];self.assertTrue(t.count_nonzero(g).item()==0)
    def test_gate_fixed_conjunction(self):
        rows=[]
        for i in range(32):
            z={'E_error':.4,'E_norm_error':.8,'plus_peak20_db':-50.,'minus_peak20_db':-55.};a=dict(z,E_error=.3,E_norm_error=.6);b=dict(a);rows.append(dict(source=str(i),group='repeat',observable=True,predictions={'C1':z,'A':a,'B':b}))
        self.assertTrue(B.gate(rows,'B')['passed']);rows[0]['predictions']['B']['minus_peak20_db']=-20.;self.assertFalse(B.gate(rows,'B')['passed']);rows[0]['predictions']['B']['minus_peak20_db']=-55.
        for r in rows:r['predictions']['B']['E_norm_error']=.75
        self.assertFalse(B.gate(rows,'B')['passed'])
    def test_stock_pair_synthetic_backward(self):
        self.assertFalse(t.cuda.is_available());t.set_num_threads(1);t.manual_seed(100);D,M,ST,d=B.C.stock();m=B.M0.stock_model(t,M);x=t.randn(2,32000)*.01;e=t.randn(1,16000)*.003;mask=t.tensor([True]);state={k:v.detach().clone() for k,v in m.state_dict().items()};rng=t.get_rng_state().clone();m.train();la,ya,_=B.loss_batch(t,m,x,e,mask,'A');la.backward();ga=[v.grad.detach().clone() for v in m.parameters() if v.requires_grad];m.load_state_dict(state);t.set_rng_state(rng);m.zero_grad(set_to_none=True);lb,yb,_=B.loss_batch(t,m,x,e,mask,'B');lb.backward();gb=[v.grad.detach().clone() for v in m.parameters() if v.requires_grad];self.assertTrue(t.equal(ya,yb) and float(lb.detach())>float(la.detach()) and all(t.isfinite(v).all().item() for v in ga+gb) and any(not t.equal(a,b) for a,b in zip(ga,gb)))
if __name__=='__main__':unittest.main(verbosity=2)
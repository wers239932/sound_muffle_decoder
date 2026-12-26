"""NumPy proof + mocked strict scope/receipt guards; no Torch or private data."""
import contextlib,math,tempfile,types,unittest,json
from pathlib import Path
import numpy as np
import det_stft as D
import b2c_train as T
import parity_det_stft as P
class Tensor(np.ndarray):
    def __new__(cls,a):return np.asarray(a).view(cls)
    def flip(self,dims):return Tensor(np.flip(self,dims))
    @property
    def device(self):return 'mockcpu'
class MockTorch:
    float32=np.dtype('float32')
    def __init__(self):
        self.enabled=True;self.warn=False;self.history=[]
        def stft(x,*args,**kw):
            self.history.append((x.copy(),args,kw));return x
        self.stft=stft
    def are_deterministic_algorithms_enabled(self):return self.enabled
    def is_deterministic_algorithms_warn_only_enabled(self):return self.warn
    def cat(self,x,dim):return Tensor(np.concatenate(x,axis=dim))
class Tests(unittest.TestCase):
    def test_exact_reflect(self):
        rng=np.random.default_rng(1);m=MockTorch()
        for n in (16000,32000):
            x=Tensor(rng.standard_normal((8,n)).astype('float32'));p=D.reflect_last(x,256,m)
            self.assertTrue(np.array_equal(p,np.pad(x,((0,0),(256,256)),mode='reflect')))
            self.assertEqual(p.shape,(8,n+512))
    def test_adjoint(self):
        rng=np.random.default_rng(2);m=MockTorch()
        for n in (16000,32000):
            x=Tensor(rng.standard_normal((2,n)));g=rng.standard_normal((2,n+512))
            adj=g[:,256:256+n].copy()
            adj[:,1:257]+=g[:,:256][:,::-1];adj[:,-257:-1]+=g[:,256+n:][:,::-1]
            left=np.sum(D.reflect_last(x,256,m)*g);right=np.sum(x*adj)
            self.assertAlmostEqual(float(left),float(right),places=10)
            # Direct derivative via one reflected-pad index per destination.
            indices=np.pad(np.arange(n),(256,256),mode='reflect')
            direct=np.zeros((2,n))
            for j in (0,1):np.add.at(direct[j],indices,g[j])
            self.assertTrue(np.allclose(adj,direct,rtol=0,atol=1e-14))
    def test_scoped_signature(self):
        m=MockTorch();orig=m.stft;x=Tensor(np.arange(32000,dtype=np.float32)[None]);w=Tensor(np.ones(512,dtype=np.float32))
        with D.scope(m) as calls:
            y=m.stft(x,512,128,512,window=w,return_complex=True)
            self.assertEqual(calls,[(1,32000)]);self.assertEqual(y.shape,(1,32512));self.assertIs(m.history[0][2]['center'],False)
            with self.assertRaises(ValueError):m.stft(x,512,128,512,window=w,return_complex=True,center=False)
            with self.assertRaises(ValueError):m.stft(x,1024,128,512,window=w,return_complex=True)
            with self.assertRaises(RuntimeError):
                with D.scope(m):pass
        self.assertIs(m.stft,orig)
        m.warn=True
        with self.assertRaises(RuntimeError):
            with D.scope(m):pass
        self.assertIs(m.stft,orig)
        m.warn=False
        with self.assertRaises(RuntimeError):
            with D.scope(m):m.stft=lambda *_:None
        self.assertIs(m.stft,orig)
    def test_synthetic_real_geometry(self):
        x,s,n,o,h,t=P.synthetic();self.assertEqual(x.shape,(8,32000));self.assertEqual(s.shape,(8,64000));self.assertEqual(n.shape,(8,64000));self.assertEqual(len(h),64)
        self.assertTrue(np.array_equal(n[0],n[1]));self.assertFalse(np.any(n[:2]))
    def test_old_failed_plan_guard(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t);(p/'orders.npz').write_bytes(b'orders');log=p/'actual_error.log';log.write_text('RuntimeError: reflection_pad1d_backward_out_cuda does not have a deterministic implementation',encoding='utf8')
            (p/'PLAN.json').write_text(json.dumps(dict(schema='B2c-one-factor-phase-v1',tools={'b2c_train.py':T.OLD_TRAINER_SHA},order_file_sha=T.digest(p/'orders.npz'))),encoding='utf8')
            _,r=T.previous_failure(p,log);self.assertEqual(r['optimizer_artifacts'],0)
            (p/'optimizer.pt').write_bytes(b'no')
            with self.assertRaises(ValueError):T.previous_failure(p,log)
    def test_parity_receipt_guard(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t);h=T.tool_hashes();env={'gpu':'mock'}
            report=dict(passed=True,parent_sha256='p',environment=env,tools=h,optimizer_steps=0,cpu_stock_adapter_pass=True,cuda_forward_exact_pass=True,cuda_repeat_bitwise_pass=True,canonical_val_forward_exact_pass=True,canonical_val_forward=dict(scenes=12,offsets=17,tested_inputs=204,stock_adapter_exact=True,max_abs=0,data_sha256={k:T.p2.EXPECTED[k] for k in ('val.npy','val.json','train.json')}))
            (p/'parity_report.json').write_text(json.dumps(report),encoding='utf8')
            (p/'PARITY_READY.json').write_text(json.dumps(dict(state='READY',passed=True,parent_sha256='p',environment=env,adapter_sha256=h['det_stft.py'],trainer_sha256=h['b2c_train.py'],parity_script_sha256=h['parity_det_stft.py'],report_sha256=T.digest(p/'parity_report.json'),optimizer_steps=0)),encoding='utf8')
            r=T.parity_ready(p,'p',env);self.assertEqual(r['report_sha'],T.digest(p/'parity_report.json'))
            with self.assertRaises(ValueError):T.parity_ready(p,'x',env)
            (p/'parity_report.json').write_text('{}',encoding='utf8')
            with self.assertRaises(ValueError):T.parity_ready(p,'p',env)
if __name__=='__main__':unittest.main(verbosity=2)

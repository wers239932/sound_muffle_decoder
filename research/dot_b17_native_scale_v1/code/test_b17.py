"""CPU synthetic-only tests. No canonical cache, no optimizer, no GPU, no user audio."""
import ast,collections,os,sys,unittest
from pathlib import Path
import numpy as np
import b17_core as C
import b17_scale as H
ROOT=Path(__file__).resolve().parent.parent
CODE=ROOT/'dot_inputs_b13_runner_r1'/'code'
REPO=ROOT/'dot_inputs_b2'/'pinned_fe16_lf'

def toy():
    z=[]
    for g in C.CLASSES:
        for j in range(12):
            z.append(dict(index=len(z),split='train',group=g,source=None if g=='none' else f'{g}-{j}',creator=None if g=='none' else f'creator-{g}-{j}',speaker=f'spk{j}'))
    return z

class T(unittest.TestCase):
    def test_ast_and_sha_literals(self):
        for n in ('b17_core.py','b17_scale.py'):
            ast.parse(Path(__file__).with_name(n).read_text(encoding='utf8'))
        for k,v in vars(H).items():
            if k.endswith('_SHA'):self.assertEqual(len(v),64)
        self.assertEqual(C.WD,.0002);self.assertEqual(C.STEPS,2000);self.assertEqual(C.BATCH,24)
    def test_order_exact_B13(self):
        sys.path.insert(0,str(CODE));import b13_preflight as P
        z=toy();o=C.schedule(z);old=P.schedule(z)
        self.assertTrue(np.array_equal(o[:240],old));self.assertEqual(o.shape,(2000,24));by={v['index']:v for v in z}
        for r in o[::251]:self.assertEqual(collections.Counter(by[int(k)]['group'] for k in r),collections.Counter({g:4 for g in C.CLASSES}))
    def test_donor_split_and_determinism(self):
        z=toy();di,sn=C.donor_plan(z);dd,ss=C.donor_plan(z)
        self.assertTrue(np.array_equal(di,dd) and np.array_equal(sn,ss));by={v['index']:v for v in z}
        for i,v in enumerate(z):
            sp=[by[int(k)]['speaker'] for k in di[i]];self.assertEqual(len(set(sp)),8);self.assertNotIn(v['speaker'],sp)
        bad=[dict(r) for r in z];bad[0]['split']='val'
        with self.assertRaises(ValueError):C.donor_plan(bad)
    def test_slot_cycle_no_replacement(self):
        order=np.array([[1,2],[1,2],[1,2],[1,2],[1,2],[1,2],[1,2],[1,2],[1,2],[1,2]])
        self.assertEqual(C.slot_schedule(order,8)[:,0].tolist(),[0,1,2,3,4,5,6,7,8,0]);self.assertEqual(C.slot_schedule(order,4)[:,1].tolist(),[0,1,2,3,4,0,1,2,3,4])
    def test_timing_count(self):
        self.assertEqual(len(H.timing_ids(toy())),32)
    def test_stock_mix_and_D_synthetic_only(self):
        sys.path.insert(0,str(REPO));from src.audio_utils import mix_at_active_snr,frame_vad;from src.denoisers import apply_denoiser
        rng=np.random.default_rng(195018);s=rng.normal(0,.04,C.LENGTH).astype(np.float32);n=rng.normal(0,.025,C.LENGTH).astype(np.float32)
        x,y,z,d=C.recompose(n,s,6.,'texture',mix_at_active_snr,frame_vad);self.assertTrue(d['accepted']);self.assertLess(d['n_shape_rel'],1e-5);self.assertAlmostEqual(d['actual_active_snr_db'],6.,places=1)
        self.assertEqual(d['n_original_sha256'],C.bsha(n));self.assertEqual(d['n_scaled_sha256'],C.bsha(z));self.assertLessEqual(d['closure_rel'],1e-6);self.assertLessEqual(d['peak'],.99001)
        q=apply_denoiser('specsub_soft',x);self.assertEqual(q.shape,(C.LENGTH,));self.assertEqual(q.dtype,np.float32);self.assertTrue(np.isfinite(q).all())
        clean=np.zeros(C.LENGTH,np.float32);x,ss,nn,d=C.recompose(clean,s,0.,'none',mix_at_active_snr,frame_vad);self.assertTrue(d['accepted']);self.assertEqual(np.count_nonzero(nn),0)
        with self.assertRaises(ValueError):C.recompose(n,s,0.,'none',mix_at_active_snr,frame_vad)
    def test_target_feature_exact_synthetic(self):
        sys.path.insert(0,str(REPO));sys.path.insert(0,str(CODE));from src.audio_utils import mix_at_active_snr,frame_vad;from src.denoisers import apply_denoiser;import b13_features as F
        rng=np.random.default_rng(195020);z=rng.normal(0,.03,(2,3,C.LENGTH)).astype(np.float32);fit=[dict(index=k,split='train',speaker=f'spk{k}',source=f'src{k}',creator=f'cr{k}',group='texture',row_sha=C.bsha(z[k,0])) for k in range(2)];fmap={r['index']:r for r in fit};di=np.array([[1],[0]]);sn=np.array([[6.],[6.]],dtype=np.float32)
        y,target,d=H.build_one(z,fit,fmap,di,sn,0,0,lambda x:apply_denoiser('specsub_soft',x),mix_at_active_snr,frame_vad,F)
        self.assertTrue(d['accepted']);self.assertEqual(target.shape,(16000,));self.assertEqual(C.bsha(target),d['x_target_sha256']);self.assertEqual(C.bsha(y),d['x_feature_sha256']);self.assertTrue(np.array_equal(y,F.feature(target[None])[0]))
    def test_model_cpu_forward_backward_repeat(self):
        import torch as t;t.set_num_threads(1);t.use_deterministic_algorithms(True,warn_only=False);t.manual_seed(45);m=C.build_model(t).cpu();num=sum(v.numel() for v in m.parameters());self.assertEqual(num,493214);print('CPU_SYNTHETIC_PARAMETERS',num)
        x=t.from_numpy(np.random.default_rng(195019).normal(0,.1,(2,3,64,101)).astype(np.float32));labels=t.tensor([0,1]);repeat=[]
        for i in range(2):
            m.zero_grad(set_to_none=True);g,f=m(x);self.assertEqual(tuple(g.shape),(2,6));self.assertEqual(tuple(f.shape),(2,23));loss=t.nn.functional.cross_entropy(g,labels)+.25*t.nn.functional.cross_entropy(f,labels);loss.backward();self.assertTrue(all(v.grad is not None and t.isfinite(v.grad).all() for v in m.parameters()));repeat.append((g.detach().clone(),f.detach().clone(),[v.grad.detach().clone() for v in m.parameters()]))
        self.assertTrue(t.equal(repeat[0][0],repeat[1][0]) and t.equal(repeat[0][1],repeat[1][1]) and all(t.equal(a,b) for a,b in zip(repeat[0][2],repeat[1][2])))
if __name__=='__main__':unittest.main()
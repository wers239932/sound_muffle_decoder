import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from src import p18_events as events
from src.p18_e_block import boot_recall_diff
from src.p18_wfamily import merge_grads


class AuditTests(unittest.TestCase):
    def test_conflict_full_space(self):
        ps = [torch.nn.Parameter(torch.ones(1)) for _ in range(4)]
        ps[0].grad = torch.tensor([1.])
        ps[2].grad = torch.tensor([2.])
        conflict, dot, norm = merge_grads(ps, [torch.tensor([-5.]), torch.tensor([3.]), None, None])
        self.assertEqual((conflict, dot, norm), (True, -5., 5.))
        self.assertEqual([p.grad.item() for p in ps[:3]], [-3., 3., 4.])
        self.assertIsNone(ps[3].grad)

    def test_recording_keeps_levels_paired(self):
        x = pd.DataFrame(dict(src_category=['a']*4, src_file=['x','x','y','y'],
                              lvl_db=[-12,-20]*2, pair=range(4), matched=[1,0,0,1]))
        y = x.assign(matched=0)
        self.assertEqual(boot_recall_diff(x, y, np.random.default_rng(7)), (50., 50.))
        with self.assertRaises(ValueError):
            boot_recall_diff(x, y.iloc[::-1], np.random.default_rng(7))

    def test_cache_isolates_weights_and_legacy(self):
        data = dict.fromkeys(['y_plus','y_minus','y_extra'], np.ones(1))
        with tempfile.TemporaryDirectory() as folder, patch.object(events, 'CACHE', Path(folder)):
            for key, factor, expected in [(None,1,1), ('a',2,2), ('b',3,3), ('a',4,2)]:
                out = events.system_cache('val','w_same',data,fn=lambda x: x*factor,cache_id=key)
                self.assertEqual(out['plus'].item(), expected)

    def test_input_invalidates_cache(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(events, 'CACHE', Path(folder)):
            for value in (1., 3.):
                out = events.system_cache('train','w',{'y_extra':np.array([value])},
                                          keys=('extra',),fn=lambda x:x,cache_id='same')
                self.assertEqual(out['extra'].item(), value)

    def test_freesound_takes_stay_together(self):
        x = pd.DataFrame(dict(src_category=['a']*4, src_file=['1-77-A-1.wav']*2+['1-77-B-1.wav']*2,
                              lvl_db=[-12,-20]*2, pair=range(4), matched=[1,1,0,0]))
        self.assertEqual(boot_recall_diff(x,x.assign(matched=0),np.random.default_rng(7)), (50.,50.))

    def test_unknown_weights_always_recompute(self):
        data = dict.fromkeys(['y_plus','y_minus','y_extra'], np.ones(1))
        with tempfile.TemporaryDirectory() as folder, patch.object(events, 'CACHE', Path(folder)):
            events.system_cache('train','legacy',data,fn=lambda x: x)
            out = events.system_cache('train','legacy',data,fn=lambda x: 2*x)
            self.assertEqual(out['extra'].item(), 2)

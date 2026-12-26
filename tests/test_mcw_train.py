import unittest

import numpy as np
import torch

from src.losses import compute_noise_loss
from src.mcw_train import (
    VARIANTS,
    _clean_loss_stats,
    batch_digest,
    clean_mask_of,
    state_dict_sha256,
    stratified_schedule,
    verify_epoch_indices,
)


def make_mask():
    mask = np.zeros(720, dtype=bool)
    mask[:144] = True
    np.random.default_rng(0).shuffle(mask)
    return mask


class StratifiedScheduleTests(unittest.TestCase):
    def test_composition(self):
        mask = make_mask()
        plan = stratified_schedule(mask, 45, 1)
        counts = mask[plan].sum(axis=1)
        self.assertEqual(plan.shape, (45, 16))
        self.assertEqual(sorted(counts.tolist()), sorted([3] * 36 + [4] * 9))
        flat = plan.reshape(-1)
        self.assertEqual(np.unique(flat).size, 720)
        self.assertEqual(int(flat.min()), 0)
        self.assertEqual(int(flat.max()), 719)
        self.assertEqual(int(counts.sum()), 144)

    def test_deterministic_and_epoch_varying(self):
        mask = make_mask()
        a = stratified_schedule(mask, 45, 7)
        b = stratified_schedule(mask, 45, 7)
        c = stratified_schedule(mask, 45, 8)
        d = stratified_schedule(mask, 46, 7)
        self.assertTrue(np.array_equal(a, b))
        self.assertFalse(np.array_equal(a, c))
        self.assertFalse(np.array_equal(a, d))

    def test_positions_and_batch_order_shuffled(self):
        mask = make_mask()
        plan = stratified_schedule(mask, 45, 3)
        # clean clips must not all sit at the start of every batch
        first_pos_clean = [int(mask[row[0]]) for row in plan]
        self.assertTrue(any(first_pos_clean) and not all(first_pos_clean))
        # batch order is shuffled: the first batch is not the first 16 indices
        self.assertNotEqual(plan[0].tolist(), list(range(16)))

    def test_rejects_wrong_clean_count(self):
        mask = np.zeros(720, dtype=bool)
        mask[:100] = True
        with self.assertRaisesRegex(ValueError, "144 clean / 576 noisy"):
            stratified_schedule(mask, 45, 1)


class VerifyEpochTests(unittest.TestCase):
    def test_accepts_valid_stratified(self):
        mask = make_mask()
        plan = stratified_schedule(mask, 46, 5)
        info = verify_epoch_indices(plan, mask, "stratified", 46, 5)
        self.assertEqual(sorted(info["clean_counts"]), sorted([3] * 36 + [4] * 9))

    def test_rejects_tampered_schedule(self):
        mask = make_mask()
        plan = stratified_schedule(mask, 46, 5).copy()
        plan[0, 0], plan[1, 0] = plan[1, 0], plan[0, 0]
        with self.assertRaisesRegex(ValueError, "differs from the regenerated plan"):
            verify_epoch_indices(plan, mask, "stratified", 46, 5)

    def test_rejects_repeats_and_gaps(self):
        mask = make_mask()
        plan = stratified_schedule(mask, 45, 1).copy()
        plan[0, 0] = plan[0, 1]
        with self.assertRaisesRegex(ValueError, "repeated"):
            verify_epoch_indices(plan, mask, "stratified", 45, 1)
        plan = stratified_schedule(mask, 45, 1).copy()
        plan[0, 0] = 999
        with self.assertRaisesRegex(ValueError, "out of range"):
            verify_epoch_indices(plan, mask, "stratified", 45, 1)

    def test_shuffle_epoch_needs_144_clean(self):
        mask = make_mask()
        plan = stratified_schedule(mask, 45, 1)
        plan[0, :3] = plan[1, :3]  # duplicates break the total, caught as repeats
        with self.assertRaisesRegex(ValueError, "repeated"):
            verify_epoch_indices(plan, mask, "shuffle")


class DigestTests(unittest.TestCase):
    def test_little_endian_int64(self):
        a = batch_digest([[1, 2], [3, 4]])
        b = hashlib_ref([[1, 2], [3, 4]])
        self.assertEqual(a, b)
        self.assertNotEqual(a, batch_digest([[1, 3], [2, 4]]))

    def test_native_and_le_agree_on_le_hosts(self):
        idx = np.arange(32).reshape(2, 16)
        self.assertEqual(batch_digest(idx), batch_digest(idx.astype(">i8").astype(int)))


def hashlib_ref(indices):
    import hashlib

    return hashlib.sha256(
        np.asarray(indices, dtype="<i8").tobytes(order="C")
    ).hexdigest()


class VariantTableTests(unittest.TestCase):
    def test_variants(self):
        self.assertEqual(VARIANTS["M0"], dict(w_clean=2.0, sampler="shuffle"))
        self.assertEqual(VARIANTS["M1"], dict(w_clean=4.0, sampler="shuffle"))
        self.assertEqual(VARIANTS["M2"], dict(w_clean=8.0, sampler="shuffle"))
        self.assertEqual(VARIANTS["M3"], dict(w_clean=2.0, sampler="stratified"))


class CleanStatsTests(unittest.TestCase):
    def test_stats(self):
        steps = [
            dict(step=1, clean_count=0, clean_raw=0.0, clean_clamped=False),
            dict(step=2, clean_count=3, clean_raw=2.0, clean_clamped=False),
            dict(step=3, clean_count=4, clean_raw=60.0, clean_clamped=True),
            dict(step=4, clean_count=2, clean_raw=4.0, clean_clamped=False),
        ]
        s = _clean_loss_stats(steps)
        self.assertEqual(s["clean_steps_with_clean"], 3)
        self.assertEqual(s["empty_clean_batches"], 1)
        self.assertEqual(s["clean_raw_median"], 4.0)
        self.assertEqual(s["clean_raw_max"], 60.0)
        self.assertEqual(s["saturated_steps"], 1)
        self.assertAlmostEqual(s["saturated_share"], 1 / 3)

    def test_all_empty(self):
        s = _clean_loss_stats(
            [dict(step=1, clean_count=0, clean_raw=0.0, clean_clamped=False)]
        )
        self.assertEqual(s["clean_steps_with_clean"], 0)
        self.assertIsNone(s["clean_raw_median"])


class LossStatsTests(unittest.TestCase):
    def test_clean_weighted_matches_w_clean(self):
        torch.manual_seed(0)
        wav = (
            torch.randn(4, 320) * 0.001
        )  # quiet output: clean_raw stays below the clamp
        noise = torch.zeros(4, 320)  # all clean
        speech = torch.randn(4, 320)
        cplx = torch.randn(4, 2, 256, 50) * 0.01
        _, s2 = compute_noise_loss(
            wav, noise, speech, cplx, sp_bin_mode="residual", w_clean=2.0
        )
        _, s4 = compute_noise_loss(
            wav, noise, speech, cplx, sp_bin_mode="residual", w_clean=4.0
        )
        self.assertEqual(s2["clean_count"], 4)
        self.assertEqual(s2["clean_raw"], s4["clean_raw"])
        self.assertAlmostEqual(s4["clean"], s2["clean"])
        self.assertAlmostEqual(4.0 * s4["clean"], 2.0 * s2["clean"] * 2.0)
        self.assertGreater(s2["clean_raw"], 0.0)
        self.assertFalse(s2["clean_clamped"])


class InitWeightsTests(unittest.TestCase):
    def test_seed_init_deterministic(self):
        from src.mcw_train import ARCH, BASE_CH
        from src.exp9_two_stage_bgvoice import build_model

        hashes = []
        for _ in range(2):
            torch.manual_seed(45)
            m = build_model(ARCH, base_ch=BASE_CH)
            hashes.append(state_dict_sha256(m))
        self.assertEqual(hashes[0], hashes[1])
        torch.manual_seed(46)
        self.assertNotEqual(
            state_dict_sha256(build_model(ARCH, base_ch=BASE_CH)), hashes[0]
        )


if __name__ == "__main__":
    unittest.main()

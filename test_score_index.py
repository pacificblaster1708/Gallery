"""Run from the Gallery folder with python -m unittest -v test_score_index."""
import json
import unittest
import numpy as np

import score_index as si

try:
    import torch
except ImportError:
    torch = None


def oracle(code, gallery, ticks):
    # A slow independent stable ranking by (full L1 distance, archive id).
    def one(x, t):
        visible = [v if v <= t else 9 for v in x]
        dist = [sum(abs(int(a) - int(b)) for a, b in zip(visible, g)) for g in gallery]
        return sorted(range(len(gallery)), key=lambda j: (dist[j], j))[:10]
    return np.array([[one(x, t) for t in ticks] for x in code], dtype=np.int64)


class ScoreIndexTest(unittest.TestCase):
    def samples(self):
        rng = np.random.default_rng(9102)
        for n, m, d in ((1, 1, 1), (5, 16, 7), (32, 11, 21), (35, 29, 4)):
            x = rng.integers(1, 10, (n, d), dtype=np.int32)
            y = rng.integers(1, 10, (m, d), dtype=np.int32)
            if m > 1:
                y[0] = y[1]
                y[:, 0] = 9
                x[0] = 9
            yield x, y
        yield np.ones((2, 6), np.int32), np.full((17, 6), 9, np.int32)
        yield np.full((2, 6), 9, np.int32), np.ones((17, 6), np.int32)

    def test_exact_prefix_rankings_and_no_mutation(self):
        for x, y in self.samples():
            old_x = x.copy()
            old_y = y.copy()
            for ticks in ((1, 2, 4, 8), (2, 3, 6), (8,), tuple(range(1, 9))):
                np.testing.assert_array_equal(si.rank_prefixes(x, y, ticks), oracle(x, y, ticks))
            np.testing.assert_array_equal(old_x, x)
            np.testing.assert_array_equal(old_y, y)

    def test_prefix_causality(self):
        x = np.array([[1, 5, 8, 2, 9], [1, 9, 5, 2, 6]])
        y = np.random.default_rng(0).integers(1, 10, size=(16, 5))
        ids = si.rank_prefixes(x, y)
        np.testing.assert_array_equal(ids[0, :3], ids[1, :3])

    def test_read_counts_and_bytes(self):
        x = np.array([[1, 2, 9], [9, 3, 7]], dtype=np.int64)
        y = np.array([[2, 8, 9], [9, 4, 1], [9, 8, 7]], dtype=np.int64)
        result = si.assess(x, y, device="cpu", repeats=2)
        json.dumps(result, allow_nan=False)
        self.assertTrue(result["exact_agreement"])
        self.assertEqual(result["index_entries"], 6)
        self.assertEqual(result["index_bytes"], 4*6 + 4*3 + 8*4)
        self.assertEqual(result["dense_gallery_bytes"], 4*3*3)
        self.assertEqual(set(result["timing"]), {"1", "2"})
        trace = result["work"]["incremental"]
        self.assertEqual(trace["postings_read"], 1 + 3 + 3 + 2)
        self.assertEqual(trace["events_processed"], 4)
        self.assertEqual(trace["posting_payload_bytes"], 36)
        self.assertEqual(trace["score_initializations"], 6)
        self.assertEqual(trace["sort_input_records"], 24)
        replay = result["work"]["posting_restart"]
        self.assertEqual(replay["postings_read"], 1 + 4 + 7 + 9)
        self.assertEqual(replay["score_initializations"], 24)
        self.assertEqual(result["work"]["dense_restart"]["pair_coordinate_evaluations"], 72)
        for batch in result["timing"].values():
            for timings in batch["methods"].values():
                self.assertEqual(len(timings["samples_ms"]), 2)
                self.assertIsNone(timings["peak_extra_cuda_bytes"])

    def test_one_record_and_no_pulses(self):
        result = si.assess([[9]], [[9]], "cpu", ticks=(8,), repeats=1)
        self.assertEqual(result["topk"], 1)
        self.assertEqual(result["index_entries"], 0)
        self.assertEqual(result["work"]["incremental"]["postings_read"], 0)
        self.assertEqual(set(result["timing"]), {"1"})

    def test_bad_inputs(self):
        for x, y in (([[1, 2]], [[3]]), ([], []), ([[0]], [[2]]), ([[10]], [[1]]),
                     ([[2.3]], [[9]]), ([[np.nan]], [[8]]), ([[1]], [[np.inf]])):
            with self.assertRaises(ValueError):
                si.rank_prefixes(x, y)
        for t in ((), (0,), (9,), (2, 1), (2, 2)):
            with self.assertRaises(ValueError):
                si.rank_prefixes([[2]], [[5]], t)
        with self.assertRaises(ValueError):
            si.assess([[1]], [[1]], "cpu", repeats=0)

    @unittest.skipIf(torch is None, "torch is not installed")
    def test_torch_operators_on_host(self):
        # Exercise torch's scatter and list expansion even on GPU-less machines.
        ticks = (1, 2, 4, 8)
        for x, y in self.samples():
            expected = oracle(x, y, ticks)
            idx = tuple(torch.as_tensor(v) for v in si._index(y))
            dense = si._dense(torch.as_tensor(x).float(), torch.as_tensor(y).float(), ticks, torch)
            np.testing.assert_array_equal(dense.numpy(), expected)
            for restart in (False, True):
                ids = si._postings(torch.as_tensor(x), idx, ticks, restart, torch)
                np.testing.assert_array_equal(ids.numpy(), expected)

    @unittest.skipUnless(torch is not None and torch.cuda.is_available(), "requires CUDA")
    def test_cuda_all_and_mixed_silence(self):
        for x, y in self.samples():
            result = si.assess(x, y, "cuda", repeats=1)
            self.assertTrue(result["exact_agreement"])
            self.assertEqual(set(result["timing"]), {"1", str(min(32, len(x)))})
            json.dumps(result, allow_nan=False)
            for measures in result["timing"]["1"]["methods"].values():
                self.assertIsInstance(measures["peak_extra_cuda_bytes"], int)


if __name__ == "__main__":
    unittest.main()

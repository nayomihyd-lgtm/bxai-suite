import unittest
import numpy as np
from bxai_vc import BXAIResolverStore, apply_o1_zones, make_binary_dna
class TestSuiteV058(unittest.TestCase):
    def test_resolver_o1_slots(self):
        store = BXAIResolverStore()
        _, k = make_binary_dna(0, False, 'camera', 0, 2, 0, False)
        store.store(k, {'ok': True})
        self.assertEqual(store.lookup(k), {'ok': True})
    def test_zone_skip_static(self):
        store = BXAIResolverStore()
        ref = np.full((64, 64, 3), 100, dtype=np.uint8)
        _, k = make_binary_dna(0, False, 'camera', 0, 2, 0, False)
        store.store(k, {'ok': True})
        out, skipped, total = apply_o1_zones(ref, ref, store, 'camera', 0, 2, False, zone_skip_mse=18.0)
        self.assertEqual(total, 1)
        self.assertEqual(skipped, 1)

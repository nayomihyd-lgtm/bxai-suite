import unittest
import numpy as np
from bx_codec import dct_quantize_fast, dequant_idct_fast, get_q_pair, pack_frame_planes_sparse, unpack_frame_planes_sparse
class TestBXCodec(unittest.TestCase):
    def test_roundtrip_16x16(self):
        q, inv_q = get_q_pair(24, 'ssim')
        plane = np.full((64, 64), 128, dtype=np.uint8)
        qp = dct_quantize_fast(plane, inv_q)
        rec = unpack_frame_planes_sparse(pack_frame_planes_sparse([qp, qp, qp]))
        self.assertEqual(dequant_idct_fast(rec[0], q).shape, (64, 64))

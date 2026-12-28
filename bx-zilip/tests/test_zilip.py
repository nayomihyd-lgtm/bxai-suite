import unittest
from bx_zilip import bx_zilip_pack, bx_zilip_unpack
class TestBXZilip(unittest.TestCase):
    def test_roundtrip(self):
        raw = (b'\x00' * 300) + b'ABCD' * 100
        self.assertEqual(bx_zilip_unpack(bx_zilip_pack(raw, entropy='zlib')), raw)

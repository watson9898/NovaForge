import math
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

from nova_forge.cad import build, inspect_stl
from nova_forge.domain_router import is_cad


class TestProfile(unittest.TestCase):
    def test_selection(self):
        self.assertTrue(is_cad("MODELAGEM 3D"))
        self.assertTrue(is_cad("crie um suporte.stl"))
        self.assertFalse(is_cad("cadastro de peças"))


@unittest.skipUnless(all(find_spec(p) for p in ("trimesh", "manifold3d", "scipy")), "extra cad")
class TestCad(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "teste.stl"
        self.box = {"op": "box", "size": [20, 15, 4]}

    def test_roundtrip(self):
        rep = build(self.box, self.path)
        self.assertEqual(rep["size"], [20, 15, 4])
        self.assertEqual(rep["volume"], 1200)
        self.assertEqual(inspect_stl(self.path), rep)
        with self.assertRaises(FileExistsError):
            build(self.box, self.path)

    def test_negative(self):
        with self.assertRaises(ValueError):
            build({"op": "box", "size": [20, -15, 4]}, self.path)
        self.assertFalse(self.path.exists())

    def test_hole(self):
        hole = {"op": "cylinder", "diameter": 5, "height": 6, "at": [3, 0, 0]}
        report = build({"op": "difference", "parts": [self.box, hole]}, self.path)
        self.assertAlmostEqual(report["volume"], 1200 - 25 * math.pi, delta=0.04)
        self.assertEqual(report["components"], 1)
        self.assertTrue(report["watertight"])

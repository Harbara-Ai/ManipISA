import importlib.util
from pathlib import Path
import sys
import unittest
ROOT=Path(__file__).resolve().parents[1]

class SourceTests(unittest.TestCase):
    def test_base_and_variant_geometries_match_robocasa(self):
        base=(ROOT/'src/manipisa_robodojo/point_geometry.py').read_bytes()
        for group in 'BCDEFG':self.assertEqual((ROOT/f'variants/{group}/manipisa_robodojo/point_geometry.py').read_bytes(),base)
        self.assertEqual((ROOT/'integrations/robocasa/point_geometry.py').read_bytes(),base)
    def test_public_source_has_no_local_author_paths(self):
        for directory in ('src','scripts','tests'):
            for path in (ROOT/directory).rglob('*.py'):
                self.assertNotIn('/'+'Users'+'/',path.read_text())
    def test_real_sam_and_simulators_not_imported_during_offline_core(self):
        for name in ('torch','sam3','isaacsim','sapien','robocasa','robosuite'):
            self.assertNotIn(name,sys.modules)

from pathlib import Path
import unittest

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


class PublicationLayoutTest(unittest.TestCase):
    def test_franka_lut_is_module_relative_and_valid(self):
        source = (ROOT / "vla_agent.py").read_text(encoding="utf-8")
        self.assertIn(
            'Path(__file__).resolve().parent / "franka_lut_data.npz"',
            source,
        )
        with np.load(ROOT / "franka_lut_data.npz", allow_pickle=False) as lut:
            self.assertEqual(lut["points"].shape, (9450, 3))
            self.assertEqual(lut["m_eff"].shape, (9450,))
            self.assertTrue(np.isfinite(lut["points"]).all())
            self.assertTrue(np.isfinite(lut["m_eff"]).all())


    def test_required_lut_is_not_gitignored(self):
        ignore = (ROOT.parent / ".gitignore").read_text(encoding="utf-8")
        self.assertNotIn("vlm_panda/franka_lut_data.npz", ignore)
        self.assertNotIn("\nfranka_lut_data.npz\n", f"\n{ignore}\n")

    def test_mutable_output_defaults_are_environment_driven(self):
        e2a = (ROOT / "e2a_experiment_runner.py").read_text(encoding="utf-8")
        q4 = (ROOT / "q4_runner.py").read_text(encoding="utf-8")
        self.assertIn('"E2A_RESULTS_ROOT"', e2a)
        self.assertIn('"MOVEIT2_SEMANTIC_CONTRACT_RUNTIME_ROOT"', e2a)
        self.assertIn('"Q4_OUTPUT_ROOT"', q4)
        self.assertIn('"MOVEIT2_SEMANTIC_CONTRACT_RUNTIME_ROOT"', q4)


if __name__ == "__main__":
    unittest.main()

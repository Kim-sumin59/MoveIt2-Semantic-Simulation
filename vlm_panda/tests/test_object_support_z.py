import ast
from pathlib import Path
import unittest


VLM_DIR = Path(__file__).resolve().parents[1]


def _literal_assignment(path: Path, name: str):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in tree.body:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target = node.targets[0]
        if isinstance(target, ast.Name) and target.id == name:
            return ast.literal_eval(node.value)
    raise AssertionError(f"missing literal assignment: {name}")


class ObjectSupportZTests(unittest.TestCase):
    def test_q4_production_support_heights_are_frozen(self):
        values = _literal_assignment(
            VLM_DIR / "vlm_cfg.py", "Q4_PRODUCTION_SUPPORT_Z_M")
        self.assertEqual(values, {
            "banana": 0.049218181520700455,
            "plate": 0.044312216341495514,
            "mug": 0.05570481717586517,
            "spam": 0.05679455026984215,
            "mustard": 0.11060169339179993,
        })
        self.assertTrue(all(value > 0.01 for value in values.values()))

    def test_active_scenarios_do_not_use_common_default_z(self):
        main = (VLM_DIR / "vlm_cfg.py").read_text(encoding="utf-8")
        q2s1 = (VLM_DIR / "vlm_cfg_q2s1.py").read_text(encoding="utf-8")
        q2s2 = (VLM_DIR / "vlm_cfg_q2s2.py").read_text(encoding="utf-8")
        self.assertEqual(main.count("DEFAULT_Z"), 2)
        self.assertNotIn("DEFAULT_Z", q2s1)
        self.assertNotIn("DEFAULT_Z", q2s2)
        for name in (
                "BANANA_SUPPORT_Z", "PLATE_SUPPORT_Z", "MUG_SUPPORT_Z",
                "SPAM_SUPPORT_Z", "MUSTARD_SUPPORT_Z"):
            self.assertIn(name, main)
            self.assertIn(name, q2s1)
        self.assertIn("MUG_SUPPORT_Z", q2s2)
        self.assertIn("PLATE_SUPPORT_Z", q2s2)

    def test_q1s2_scaled_obstacles_preserve_vertical_scale(self):
        source = (VLM_DIR / "vlm_cfg.py").read_text(encoding="utf-8")
        self.assertIn("q1s2_spam_support_z = SPAM_SUPPORT_Z * 1.8", source)
        self.assertIn("q1s2_mug_support_z = MUG_SUPPORT_Z * 1.8", source)


if __name__ == "__main__":
    unittest.main()

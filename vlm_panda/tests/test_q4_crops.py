import math
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

VLM_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(VLM_DIR))

from q4_common import (  # noqa: E402
    associate_dino_boxes,
    bbox_iou,
    expand_bbox,
    fixed_crop_bounds,
    pixel_to_world,
    world_to_pixel,
)
from experiments_Q4 import _fixed_centroid_crop  # noqa: E402
from vla_policy_helpers import (  # noqa: E402
    NAMING_PROMPT,
    UPRIGHT_PROMPT,
    classify_upright_for_analysis,
    normalize_name_for_counting,
    parse_production_name,
    parse_production_upright,
)


class Q4CropAndParserTest(unittest.TestCase):
    def test_prompt_bytes_are_exact(self):
        self.assertEqual(NAMING_PROMPT.encode(), b"<image> What is this object?")
        self.assertEqual(
            UPRIGHT_PROMPT.encode(),
            b"<image> Is this a vessel designed to hold liquid? Answer one word only. yes or no.",
        )

    def test_production_and_analysis_parsers_are_separate(self):
        self.assertEqual(parse_production_name(" Spam can  "), "spam")
        self.assertEqual(parse_production_name("robot arm"), "unknown")
        self.assertEqual(normalize_name_for_counting(" Spam   can  "), "spam can")
        normalized, production_word, production_bool = parse_production_upright("yes.")
        self.assertEqual(normalized, "yes.")
        self.assertEqual(production_word, "")
        self.assertFalse(production_bool)
        self.assertEqual(classify_upright_for_analysis("yes."), ("yes", "yes", True))
        self.assertEqual(classify_upright_for_analysis("perhaps"), ("perhaps", "invalid", False))
        self.assertEqual(parse_production_name(""), "unknown")
        self.assertEqual(parse_production_name("UNANSWERABLE"), "unknown")
        self.assertEqual(classify_upright_for_analysis(""), ("", "invalid", False))

    def test_projection_matches_direct_production_matrix_equation(self):
        intrinsics = {"fx_px": 733.0, "fy_px": 733.0, "cx_px": 320.0, "cy_px": 240.0}
        camera_position = [0.5, 1.5, 1.0]
        camera_orientation = [0.0, 0.0, -0.887, 0.462]
        point = [0.45, 0.55, 0.10]
        pixel = world_to_pixel(
            point, camera_position, camera_orientation, intrinsics,
            pitch_correction_deg=-1.0, image_size=[640, 480])
        self.assertIsNotNone(pixel)

        # Independent transcription of production's R_cam @ R_pitch then R.T @ delta.
        w, x, y, z = camera_orientation
        norm = math.sqrt(w*w + x*x + y*y + z*z)
        w, x, y, z = (value / norm for value in (w, x, y, z))
        rotation = [
            [1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w)],
            [2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w)],
            [2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y)],
        ]
        angle = math.radians(-1.0)
        pitch = [[1, 0, 0], [0, math.cos(angle), -math.sin(angle)],
                 [0, math.sin(angle), math.cos(angle)]]
        corrected = [[sum(rotation[i][k] * pitch[k][j] for k in range(3))
                      for j in range(3)] for i in range(3)]
        delta = [point[i] - camera_position[i] for i in range(3)]
        cam = [sum(corrected[j][i] * delta[j] for j in range(3)) for i in range(3)]
        expected = (int(cam[0] * 733.0 / cam[2] + 320.0),
                    int(cam[1] * 733.0 / cam[2] + 240.0))
        self.assertEqual(pixel, expected)

    def test_pixel_world_roundtrip_with_half_pixel_convention(self):
        intrinsics = {"fx_px": 100.0, "fy_px": 100.0, "cx_px": 320.0, "cy_px": 240.0}
        world = pixel_to_world(320, 240, 2.0, [0, 0, 0], [1, 0, 0, 0], intrinsics)
        pixel = world_to_pixel(world, [0, 0, 0], [1, 0, 0, 0], intrinsics)
        self.assertEqual(pixel, (320, 240))

    def test_crop_bounds_padding_clipping_and_iou(self):
        centered = fixed_crop_bounds((320, 240), (640, 480), 64, 32)
        self.assertEqual(centered["clipped_crop_bounds"], [256, 176, 384, 304])
        self.assertTrue(centered["valid"])
        clipped = fixed_crop_bounds((5, 5), (640, 480), 64, 32)
        self.assertTrue(clipped["was_clipped"])
        too_small = fixed_crop_bounds((0, 0), (640, 480), 64, 65)
        self.assertFalse(too_small["valid"])
        self.assertEqual(expand_bbox([2, 3, 638, 479], 10, (640, 480)), [0, 0, 640, 480])
        self.assertAlmostEqual(bbox_iou([0, 0, 10, 10], [5, 5, 15, 15]), 25 / 175)

    def test_centroid_crop_uses_production_opencv_inter_linear(self):
        image_array = np.arange(80 * 80 * 3, dtype=np.uint8).reshape(80, 80, 3)
        image = Image.fromarray(image_array, mode="RGB")
        config = {
            "camera": {"resolution": [80, 80], "production_pitch_correction_deg": 0.0},
            "upright": {"crop_half_size_px": 16, "minimum_raw_crop_size_px": 8,
                        "output_size_px": 128},
        }
        scene = {
            "camera_world_position": [0.0, 0.0, 0.0],
            "camera_projection_orientation_wxyz": [1.0, 0.0, 0.0, 0.0],
            "camera_intrinsics": {"fx_px": 40.0, "fy_px": 40.0,
                                  "cx_px": 40.0, "cy_px": 40.0},
            "production_pitch_correction_deg": 0.0,
        }
        object_meta = {"gt_centroid_world": [0.0, 0.0, 1.0]}
        with tempfile.TemporaryDirectory() as temporary:
            metadata, crop = _fixed_centroid_crop(
                image, object_meta, scene, config, Path(temporary) / "crop.png")
            expected = cv2.resize(
                image_array[24:56, 24:56], (128, 128), interpolation=cv2.INTER_LINEAR)
            self.assertEqual(metadata["clipped_crop_bounds"], [24, 24, 56, 56])
            self.assertTrue(np.array_equal(np.asarray(crop), expected))
            first_hash = metadata["upright_crop_sha256"]
            metadata_2, _ = _fixed_centroid_crop(
                image, object_meta, scene, config, Path(temporary) / "crop_2.png")
            self.assertEqual(first_hash, metadata_2["upright_crop_sha256"])

    def test_dino_matching_is_independent_and_can_reuse_bbox(self):
        boxes = [
            {"dino_bbox_index": 0, "bbox_center_world": [0.0, 0.0, 0.0]},
            {"dino_bbox_index": 1, "bbox_center_world": [0.10, 0.0, 0.0]},
        ]
        centroids = {"mug": [0.01, 0.0, 0.01], "plate": [0.09, 0.0, 0.02],
                     "mustard": [0.02, 0.0, 0.02],
                     "banana": [0.5, 0.0, 0.0]}
        result = associate_dino_boxes(
            boxes, centroids, match_xy_max_m=0.15, match_z_max_m=0.15)
        self.assertEqual(result["mug"]["dino_bbox_index"], 0)
        self.assertEqual(result["plate"]["dino_bbox_index"], 1)
        self.assertEqual(result["mustard"]["dino_bbox_index"], 0)
        self.assertIsNone(result["banana"])


if __name__ == "__main__":
    unittest.main()

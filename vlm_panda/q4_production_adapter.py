"""Offline model adapter using the same prompts, parsers, and generation as production."""

from __future__ import annotations

import os
import time
from pathlib import Path

from vla_policy_helpers import (
    GROUNDING_DINO_MODEL_ID,
    PALIGEMMA_GENERATION_ARGUMENTS,
    PALIGEMMA_MODEL_ID,
    decode_generated_answer,
)


def _load_local(loader, model_id: str, cache_path: str, **kwargs):
    try:
        return loader.from_pretrained(
            model_id, local_files_only=True, **kwargs)
    except Exception as exc:
        raise RuntimeError(
            "VLM_LOCAL_CACHE_INCOMPLETE: "
            f"model_id='{model_id}' local_files_only=True cache_path='{cache_path}'. "
            "The local cache may be incomplete or HOME/HF_HOME/HF_HUB_CACHE "
            "may point to the wrong location. No online fallback was attempted."
        ) from exc


class ProductionModelAdapter:
    """Load DINO/PaliGemma once and expose deterministic production call surfaces."""

    def __init__(self):
        self.dino_processor = None
        self.dino_model = None
        self.paligemma_processor = None
        self.paligemma_model = None
        self.torch = None
        self.dino_device = None
        self.paligemma_device = None
        self.model_load_latency_sec = None
        self.model_metadata = {}

    @staticmethod
    def validate_offline_environment() -> None:
        required = {
            "VLA_HF_LOCAL_ONLY": "1",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
        }
        mismatches = {
            key: os.environ.get(key) for key, expected in required.items()
            if os.environ.get(key) != expected
        }
        if mismatches:
            raise RuntimeError(
                "Q4_OFFLINE_ENV_REQUIRED: expected "
                f"{required}, observed mismatches={mismatches}")

    def load(self) -> dict:
        self.validate_offline_environment()
        started = time.monotonic()
        import torch
        from huggingface_hub.constants import HF_HUB_CACHE
        from transformers import (
            AutoModelForZeroShotObjectDetection,
            AutoProcessor,
            PaliGemmaForConditionalGeneration,
        )

        self.torch = torch
        cache_path = str(Path(HF_HUB_CACHE).expanduser().resolve())
        self.dino_device = torch.device("cpu")
        self.paligemma_device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu")
        self.dino_processor = _load_local(
            AutoProcessor, GROUNDING_DINO_MODEL_ID, cache_path)
        self.dino_model = _load_local(
            AutoModelForZeroShotObjectDetection,
            GROUNDING_DINO_MODEL_ID,
            cache_path,
        ).to(self.dino_device).eval()
        self.paligemma_processor = _load_local(
            AutoProcessor, PALIGEMMA_MODEL_ID, cache_path)
        self.paligemma_model = _load_local(
            PaliGemmaForConditionalGeneration,
            PALIGEMMA_MODEL_ID,
            cache_path,
            torch_dtype=torch.bfloat16,
        ).to(self.paligemma_device).eval()
        self.model_load_latency_sec = time.monotonic() - started
        self.model_metadata = {
            "dino_model_id": GROUNDING_DINO_MODEL_ID,
            "paligemma_model_id": PALIGEMMA_MODEL_ID,
            "dino_revision_or_snapshot": getattr(
                self.dino_model.config, "_commit_hash", None),
            "paligemma_revision_or_snapshot": getattr(
                self.paligemma_model.config, "_commit_hash", None),
            "processor_info": {
                "dino": type(self.dino_processor).__name__,
                "paligemma": type(self.paligemma_processor).__name__,
            },
            "cache_path": cache_path,
            "local_files_only": True,
            "model_load_latency_sec": self.model_load_latency_sec,
        }
        return dict(self.model_metadata)

    def run_dino(
        self, image, *, query: str, score_threshold: float,
        target_size: tuple[int, int],
    ) -> list[dict]:
        inputs = self.dino_processor(
            images=image, text=query, return_tensors="pt").to(self.dino_device)
        with self.torch.no_grad():
            output = self.dino_model(**inputs)
        result = self.dino_processor.post_process_grounded_object_detection(
            output,
            inputs.input_ids,
            target_sizes=[target_size],
            threshold=score_threshold,
        )[0]
        boxes = []
        for index, (bbox, score) in enumerate(zip(result["boxes"], result["scores"])):
            score_value = float(score)
            if score_value < score_threshold:
                continue
            height, width = target_size
            x1, y1, x2, y2 = [int(value) for value in bbox.tolist()]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(width, x2), min(height, y2)
            if x2 <= x1 or y2 <= y1:
                continue
            boxes.append({
                "dino_bbox_index": index,
                "dino_bbox_xyxy": [x1, y1, x2, y2],
                "dino_score": score_value,
            })
        return boxes

    def generate_paligemma(self, image, prompt: str) -> str:
        if image.mode != "RGB":
            image = image.convert("RGB")
        inputs = self.paligemma_processor(
            text=prompt, images=image, return_tensors="pt"
        ).to(self.paligemma_device)
        with self.torch.no_grad():
            output = self.paligemma_model.generate(
                **inputs, **PALIGEMMA_GENERATION_ARGUMENTS)
        decoded = self.paligemma_processor.decode(
            output[0], skip_special_tokens=True)
        return decode_generated_answer(decoded, prompt)

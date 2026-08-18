"""Q1S1 HARD 전용 online object placement.

Q4의 검증된 5-slot zigzag 좌표를 사용하되 Q4 capture/manifest 구조에는
의존하지 않는다. 기본 경로에는 jitter가 없으며, 매 scene process 시작 때
빈 slot과 object-slot permutation만 새로 추첨한다.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Mapping


Q1S1_HARD_OBJECTS = ("banana", "spam", "mug", "plate")


@dataclass(frozen=True)
class CandidateSlot:
    slot_id: str
    nominal_x: float
    nominal_y: float


@dataclass(frozen=True)
class SampledSlot:
    slot_id: str
    nominal_x: float
    nominal_y: float
    jitter_x: float
    jitter_y: float
    sampled_x: float
    sampled_y: float


@dataclass(frozen=True)
class HardPlacement:
    object_to_slot: Mapping[str, str]
    positions: Mapping[str, tuple[float, float]]
    sampled_slots: tuple[SampledSlot, ...]
    occupied_slot_ids: tuple[str, ...]
    empty_slot_id: str
    attempt_count: int
    minimum_surface_spacing_m: float


class Q1S1HardPlacementError(RuntimeError):
    """Raised when no valid HARD placement is found within the retry limit."""


# Q4 q4_output_reproducibility.yaml::final_slot_positions_xy.
Q1S1_HARD_CANDIDATE_SLOTS = (
    CandidateSlot("P0", 0.30, 0.40),
    CandidateSlot("P1", 0.53, 0.20),
    CandidateSlot("P2", 0.30, 0.00),
    CandidateSlot("P3", 0.53, -0.20),
    CandidateSlot("P4", 0.30, -0.40),
)

# Q4 production operational ROI. Footprints, not only centers, must stay inside.
Q1S1_HARD_WORKSPACE_BOUNDS = {
    "x": (0.0, 1.0),
    "y": (-0.7, 0.7),
}

# Mesh-XY convex-hull radii observed by the Q4 geometry diagnostic for the same
# assets/scales. Values are rounded upward to 0.1 mm.
Q1S1_HARD_FOOTPRINT_RADIUS_M = {
    "banana": 0.0995,
    "spam": 0.0603,
    "mug": 0.0411,
    "plate": 0.2010,
}

# Q4 geometry diagnostic collision epsilon. This does not enable Q4 collision
# validation; it is only the Q1S1 HARD placement surface-clearance contract.
Q1S1_HARD_MIN_SURFACE_SPACING_M = 0.001
Q1S1_HARD_MIN_CENTER_X_M = 0.30
Q1S1_HARD_MAX_ATTEMPTS = 10_000


def _sample_slots(rng, jitter_m: float) -> tuple[SampledSlot, ...]:
    sampled = []
    for slot in Q1S1_HARD_CANDIDATE_SLOTS:
        jitter_x = rng.uniform(-jitter_m, jitter_m) if jitter_m else 0.0
        jitter_y = rng.uniform(-jitter_m, jitter_m) if jitter_m else 0.0
        sampled.append(SampledSlot(
            slot_id=slot.slot_id,
            nominal_x=slot.nominal_x,
            nominal_y=slot.nominal_y,
            jitter_x=jitter_x,
            jitter_y=jitter_y,
            sampled_x=slot.nominal_x + jitter_x,
            sampled_y=slot.nominal_y + jitter_y,
        ))
    return tuple(sampled)


def _placement_errors(
    object_to_sampled_slot: Mapping[str, SampledSlot],
    sampled_slots: tuple[SampledSlot, ...],
    footprint_radii: Mapping[str, float],
    minimum_surface_spacing_m: float,
) -> tuple[list[str], float]:
    errors = []
    sampled_xy = {
        (round(slot.sampled_x, 12), round(slot.sampled_y, 12))
        for slot in sampled_slots
    }
    if len(sampled_slots) != 5:
        errors.append(f"candidate_slot_count={len(sampled_slots)}")
    if len(sampled_xy) != len(sampled_slots):
        errors.append("duplicate_candidate_slot_xy")

    x_min, x_max = Q1S1_HARD_WORKSPACE_BOUNDS["x"]
    y_min, y_max = Q1S1_HARD_WORKSPACE_BOUNDS["y"]
    for object_id, slot in object_to_sampled_slot.items():
        radius = float(footprint_radii[object_id])
        if slot.sampled_x < Q1S1_HARD_MIN_CENTER_X_M:
            errors.append(f"{object_id}:robot_base_center_x")
        if not (x_min <= slot.sampled_x - radius
                and slot.sampled_x + radius <= x_max
                and y_min <= slot.sampled_y - radius
                and slot.sampled_y + radius <= y_max):
            errors.append(f"{object_id}:workspace_footprint")

    minimum_surface = math.inf
    object_ids = tuple(object_to_sampled_slot)
    for index, first_id in enumerate(object_ids):
        first = object_to_sampled_slot[first_id]
        for second_id in object_ids[index + 1:]:
            second = object_to_sampled_slot[second_id]
            center_distance = math.hypot(
                first.sampled_x - second.sampled_x,
                first.sampled_y - second.sampled_y,
            )
            surface_distance = center_distance - (
                float(footprint_radii[first_id])
                + float(footprint_radii[second_id])
            )
            minimum_surface = min(minimum_surface, surface_distance)
            if surface_distance + 1e-12 < minimum_surface_spacing_m:
                errors.append(
                    f"{first_id}:{second_id}:surface_spacing={surface_distance:.9f}"
                )

    return errors, minimum_surface


def generate_q1s1_hard_placement(
    *,
    seed: int | None = None,
    rng=None,
    jitter_m: float = 0.0,
    max_attempts: int = Q1S1_HARD_MAX_ATTEMPTS,
    footprint_radii: Mapping[str, float] = Q1S1_HARD_FOOTPRINT_RADIUS_M,
    minimum_surface_spacing_m: float = Q1S1_HARD_MIN_SURFACE_SPACING_M,
) -> HardPlacement:
    """Generate one valid online placement for the fixed Q1S1 HARD objects."""
    if rng is not None and seed is not None:
        raise ValueError("provide either seed or rng, not both")
    if jitter_m < 0.0:
        raise ValueError("jitter_m must be non-negative")
    if max_attempts <= 0:
        raise ValueError("max_attempts must be positive")
    if set(footprint_radii) != set(Q1S1_HARD_OBJECTS):
        raise ValueError("footprint_radii must cover exactly the Q1S1 HARD objects")

    active_rng = rng if rng is not None else random.Random(seed)
    last_errors = []
    for attempt in range(1, max_attempts + 1):
        sampled_slots = _sample_slots(active_rng, jitter_m)
        occupied = active_rng.sample(list(sampled_slots), 4)
        shuffled_objects = list(Q1S1_HARD_OBJECTS)
        active_rng.shuffle(shuffled_objects)
        assigned = dict(zip(shuffled_objects, occupied, strict=True))

        errors, minimum_surface = _placement_errors(
            assigned,
            sampled_slots,
            footprint_radii,
            minimum_surface_spacing_m,
        )
        if errors:
            last_errors = errors
            continue

        occupied_ids = tuple(slot.slot_id for slot in occupied)
        empty_ids = {
            slot.slot_id for slot in sampled_slots
        } - set(occupied_ids)
        if len(empty_ids) != 1:
            last_errors = [f"empty_slot_count={len(empty_ids)}"]
            continue

        object_to_slot = {
            object_id: slot.slot_id for object_id, slot in assigned.items()
        }
        positions = {
            object_id: (slot.sampled_x, slot.sampled_y)
            for object_id, slot in assigned.items()
        }
        return HardPlacement(
            object_to_slot=object_to_slot,
            positions=positions,
            sampled_slots=sampled_slots,
            occupied_slot_ids=occupied_ids,
            empty_slot_id=empty_ids.pop(),
            attempt_count=attempt,
            minimum_surface_spacing_m=minimum_surface,
        )

    raise Q1S1HardPlacementError(
        "Q1S1 HARD placement exhausted "
        f"{max_attempts} attempts; last_errors={last_errors}"
    )

"""Small test-only IPC channel for the E2a Isaac/ROS observers.

The channel is activated only when a validated E2a trial config names it.  It
does not publish ROS messages and it is not part of any production recorder
schema.  A sequence counter prevents readers from accepting a torn JSON
snapshot while the single writer updates the shared buffer.
"""

from __future__ import annotations

import json
from multiprocessing import shared_memory
import struct
from typing import Any, Mapping


E2A_SHM_SIZE = 16_384
_HEADER = struct.Struct("<QI")  # even sequence, JSON byte length
_PAYLOAD_OFFSET = 16


class E2ASharedState:
    def __init__(self, name: str, *, create: bool = False) -> None:
        self._owner = bool(create)
        self._shm = shared_memory.SharedMemory(
            name=name, create=create, size=E2A_SHM_SIZE if create else 0)
        if create:
            self._shm.buf[:] = b"\0" * E2A_SHM_SIZE
            self.write({"phase": "INITIALIZING", "status": "CREATED"})

    @property
    def name(self) -> str:
        return self._shm.name

    def write(self, document: Mapping[str, Any]) -> None:
        payload = json.dumps(
            dict(document), sort_keys=True, separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
        if len(payload) > E2A_SHM_SIZE - _PAYLOAD_OFFSET:
            raise ValueError("E2A_SHARED_STATE_PAYLOAD_TOO_LARGE")
        previous = struct.unpack_from("<Q", self._shm.buf, 0)[0]
        odd = previous + 1 if previous % 2 == 0 else previous + 2
        struct.pack_into("<Q", self._shm.buf, 0, odd)
        self._shm.buf[_PAYLOAD_OFFSET:_PAYLOAD_OFFSET + len(payload)] = payload
        _HEADER.pack_into(self._shm.buf, 0, odd, len(payload))
        struct.pack_into("<Q", self._shm.buf, 0, odd + 1)

    def read(self, *, attempts: int = 8) -> dict[str, Any] | None:
        for _ in range(attempts):
            seq_before, length = _HEADER.unpack_from(self._shm.buf, 0)
            if seq_before % 2 or length <= 0:
                continue
            if length > E2A_SHM_SIZE - _PAYLOAD_OFFSET:
                raise RuntimeError("E2A_SHARED_STATE_LENGTH_CORRUPT")
            payload = bytes(
                self._shm.buf[_PAYLOAD_OFFSET:_PAYLOAD_OFFSET + length])
            seq_after = struct.unpack_from("<Q", self._shm.buf, 0)[0]
            if seq_before != seq_after or seq_after % 2:
                continue
            value = json.loads(payload.decode("utf-8"))
            if not isinstance(value, dict):
                raise RuntimeError("E2A_SHARED_STATE_ROOT_NOT_OBJECT")
            return value
        return None

    def close(self) -> None:
        self._shm.close()

    def unlink(self) -> None:
        if self._owner:
            try:
                self._shm.unlink()
            except FileNotFoundError:
                pass

    def __enter__(self) -> "E2ASharedState":
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()


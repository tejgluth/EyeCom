"""Serial frame protocol for the external display board."""

from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import List, Optional

HEADER = 0xEC
MAX_PAYLOAD = 16
FLAG_CLICK = 0x01
FLAG_TRACKING = 0x02


def crc8(data: bytes) -> int:
    crc = 0
    for byte in data:
        crc ^= byte
        for _ in range(8):
            crc = ((crc << 1) ^ 0x07) & 0xFF if crc & 0x80 else (crc << 1) & 0xFF
    return crc


def encode_frame(seq: int, x: float, y: float, flags: int = 0) -> bytes:
    if not 0 <= seq <= 255:
        raise ValueError("sequence must fit in one byte")
    payload = struct.pack("<HHB", int(round(x)) & 0xFFFF, int(round(y)) & 0xFFFF, flags & 0xFF)
    body = bytes([seq & 0xFF]) + payload
    return bytes([HEADER, len(body)]) + body + bytes([crc8(body)])


@dataclass(frozen=True)
class Frame:
    seq: int
    x: int
    y: int
    flags: int


class FrameDecoder:
    def __init__(self) -> None:
        self._buffer = bytearray()
        self.dropped = 0

    def feed(self, data: bytes) -> List[Frame]:
        self._buffer.extend(data)
        frames: List[Frame] = []
        while True:
            if len(self._buffer) < 2:
                break
            if self._buffer[0] != HEADER:
                del self._buffer[0]
                self.dropped += 1
                continue
            length = self._buffer[1]
            if length < 6 or length > MAX_PAYLOAD + 4:
                del self._buffer[0]
                self.dropped += 1
                continue
            total = length + 3
            if len(self._buffer) < total:
                break
            body = bytes(self._buffer[2 : 2 + length])
            checksum = self._buffer[2 + length]
            if crc8(body) != checksum:
                del self._buffer[0]
                self.dropped += 1
                continue
            seq = body[0]
            x, y, flags = struct.unpack("<HHB", body[1:])
            frames.append(Frame(seq=seq, x=x, y=y, flags=flags))
            del self._buffer[:total]
        return frames

#!/usr/bin/env python3
"""
Clean-Room Video Toaster ANIM / ILBM Sample Generator.

Generates 22 original, copyright-free binary reference fixtures in samples/
covering every Video Toaster container, delta codec (ANIM-5, all 6 NewTek
ANIM-7 variants, NewTek ANIM-8), N-buffer ring interleave, CrUD metadata tag,
and rendering mode (including 3-bitplane Hardware DVE Sprite 1 warp maps).

Zero third-party dependencies (Python 3.10+ stdlib only).

Usage:
    python3 tools/generate_samples.py [output_dir]
"""

from __future__ import annotations

import math
from pathlib import Path
import struct
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from toaster_anim import (  # noqa: E402
    DVE_CELL_OFFSET,
    DVE_GRID_HEIGHT,
    DVE_GRID_WIDTH,
    DVE_X_ORIGIN,
    SPRITE1_CTRL_241,
)


# ---------------------------------------------------------------------------
# IFF / ILBM / ANIM / CrUD Binary Writers
# ---------------------------------------------------------------------------

def make_chunk(chunk_id: bytes, payload: bytes) -> bytes:
    assert len(chunk_id) == 4
    pad = b"\x00" if (len(payload) & 1) else b""
    return chunk_id + struct.pack(">I", len(payload)) + payload + pad


def make_form(form_type: bytes, body: bytes) -> bytes:
    assert len(form_type) == 4
    return make_chunk(b"FORM", form_type + body)


def encode_bmhd(w: int, h: int, nplanes: int, masking: int = 0, compression: int = 1) -> bytes:
    payload = struct.pack(
        ">HHhhBBBBHBBhh",
        w, h, 0, 0, nplanes, masking, compression, 0, 0, 10, 11, w, h,
    )
    return make_chunk(b"BMHD", payload)


def encode_cmap(palette: list[tuple[int, int, int]]) -> bytes:
    buf = bytearray()
    for r, g, b in palette:
        buf.extend((r & 0xFF, g & 0xFF, b & 0xFF))
    return make_chunk(b"CMAP", bytes(buf))


def encode_anhd(
    operation: int,
    w: int,
    h: int,
    abstime: int = 0,
    reltime: int = 1,
    interleave: int = 2,
    bits: int = 0,
) -> bytes:
    # ANHD layout: op(1), mask(1), w(2), h(2), x(2), y(2), abstime(4),
    # reltime(4), interleave(1), pad0(1), bits(4) = 24 bytes + 16 pad = 40 bytes.
    payload = struct.pack(
        ">BBHHhhIIBBI",
        operation, 0, w, h, 0, 0, abstime, reltime, interleave, 0, bits,
    )
    payload += b"\x00" * (40 - len(payload))
    return make_chunk(b"ANHD", payload)


def encode_crud(is_looping: bool = False, has_latch: bool = False) -> bytes:
    """Build a trailing NewTek FORM CrUD chunk with TAGS."""
    tags = bytearray()
    if is_looping:
        tags.extend(struct.pack(">II", 0x80000011, 1))  # TagLoopAnims
    if has_latch:
        tags.extend(struct.pack(">II", 0x80000038, 1))  # TagLatchAM
        tags.extend(struct.pack(">II", 0x80000039, 1))  # TagLatchBM
    tags.extend(struct.pack(">I", 0))  # TAG_DONE
    body = make_chunk(b"TYPE", b"ANIM\x00\x00\x00\x00") + make_chunk(b"TAGS", bytes(tags))
    return make_form(b"CrUD", body)


def chunky_to_planar(chunky: bytes | bytearray, w: int, h: int, nplanes: int) -> list[bytes]:
    row_bytes = ((w + 15) // 16) * 2
    planes = [bytearray(row_bytes * h) for _ in range(nplanes)]
    for y in range(h):
        c_row = y * w
        p_row = y * row_bytes
        for x in range(w):
            v = chunky[c_row + x]
            if v:
                byte_off = p_row + (x >> 3)
                bit_mask = 0x80 >> (x & 7)
                for p in range(nplanes):
                    if v & (1 << p):
                        planes[p][byte_off] |= bit_mask
    return [bytes(p) for p in planes]


def pack_byterun1(row: bytes) -> bytes:
    out = bytearray()
    i = 0
    n = len(row)
    while i < n:
        # Check for run of >= 3 identical bytes
        run_end = i + 1
        while run_end < n and row[run_end] == row[i] and (run_end - i) < 128:
            run_end += 1
        run_len = run_end - i
        if run_len >= 3:
            out.append(257 - run_len)
            out.append(row[i])
            i = run_end
        else:
            lit_start = i
            i += 1
            while i < n and (i - lit_start) < 128:
                # Stop literal before a run of >= 3
                if i + 2 < n and row[i] == row[i + 1] == row[i + 2]:
                    break
                i += 1
            lit_len = i - lit_start
            out.append(lit_len - 1)
            out.extend(row[lit_start:i])
    return bytes(out)


def encode_body(planes: list[bytes], w: int, h: int, compression: int = 1, masking: int = 0) -> bytes:
    row_bytes = ((w + 15) // 16) * 2
    out = bytearray()
    mask_row = bytes([0xAA] * row_bytes)  # Non-zero mask row to verify decoders skip it
    for y in range(h):
        off = y * row_bytes
        for plane in planes:
            row = plane[off : off + row_bytes]
            out.extend(pack_byterun1(row) if compression == 1 else row)
        if masking == 1:
            out.extend(pack_byterun1(mask_row) if compression == 1 else mask_row)
    return make_chunk(b"BODY", bytes(out))


# ---------------------------------------------------------------------------
# Delta Encoders: Method 5, NewTek Method 7 (all 6 modes), NewTek Method 8
# ---------------------------------------------------------------------------

def encode_dlta_method5(prev_planes: list[bytes], next_planes: list[bytes], row_bytes: int, h: int) -> bytes:
    ptrs = [0] * 16
    payload = bytearray()
    base_off = 64

    for p_idx, (prev_p, next_p) in enumerate(zip(prev_planes, next_planes)):
        if prev_p == next_p:
            continue
        ptrs[p_idx] = base_off + len(payload)
        for col in range(row_bytes):
            ops: list[bytes] = []
            row = 0
            while row < h:
                # Count unchanged rows to skip
                skip = 0
                while row + skip < h and prev_p[(row + skip) * row_bytes + col] == next_p[(row + skip) * row_bytes + col]:
                    skip += 1
                if row + skip >= h:
                    break
                while skip > 0:
                    s = min(skip, 127)
                    ops.append(bytes([s]))
                    row += s
                    skip -= s
                # Check if changed bytes form a repeat run >= 3
                val = next_p[row * row_bytes + col]
                run = 1
                while (
                    row + run < h
                    and run < 255
                    and next_p[(row + run) * row_bytes + col] == val
                    and prev_p[(row + run) * row_bytes + col] != val
                ):
                    run += 1
                if run >= 3:
                    ops.append(bytes([0, run, val]))
                    row += run
                else:
                    lit = bytearray()
                    while (
                        row < h
                        and len(lit) < 127
                        and prev_p[row * row_bytes + col] != next_p[row * row_bytes + col]
                    ):
                        lit.append(next_p[row * row_bytes + col])
                        row += 1
                    ops.append(bytes([0x80 | len(lit)]) + bytes(lit))
            payload.append(len(ops))
            for op in ops:
                payload.extend(op)

    return make_chunk(b"DLTA", struct.pack(">16I", *ptrs) + bytes(payload))


def encode_dlta_method7(
    prev_planes: list[bytes],
    next_planes: list[bytes],
    row_bytes: int,
    bits: int,
    exercise_neg_skip: bool = False,
) -> bytes:
    """Encode NewTek ANIM-7 across all 6 ANHD.bits variants (0x00,0x01,0x10,0x11,0x40,0x50)."""
    if bits in (0x40, 0x50):
        unit_size = 1
        op_fmt = ">b"
        max_lit = 120
        max_rle = 120
        step = 1 if bits == 0x40 else row_bytes
    elif bits in (0x00, 0x10):
        unit_size = 2
        op_fmt = ">h"
        max_lit = 1000
        max_rle = 1000
        step = 2 if bits == 0x00 else row_bytes
    elif bits in (0x01, 0x11):
        unit_size = 4
        op_fmt = ">h"
        max_lit = 1000
        max_rle = 1000
        step = 4 if bits == 0x01 else row_bytes
    else:
        raise ValueError(f"Unsupported ANIM-7 bits: 0x{bits:02x}")

    is_vertical = bits in (0x10, 0x11, 0x50)
    out = bytearray()

    for p_idx, (prev_p, next_p) in enumerate(zip(prev_planes, next_planes)):
        plen = len(next_p)
        height = plen // row_bytes
        pos = 0

        # Optionally emit a pure skip (op=-1) forward then negative skip back on plane 0
        # so the reference sample explicitly exercises op == -1 and signed negative skips.
        if exercise_neg_skip and p_idx == 0 and plen >= unit_size * 4:
            out.extend(struct.pack(op_fmt, -1))
            out.extend(struct.pack(">h", 2))
            pos += 2 * unit_size
            out.extend(struct.pack(op_fmt, -1))
            out.extend(struct.pack(">h", -2))
            pos -= 2 * unit_size

        # Build scan order of byte offsets to diff
        if not is_vertical:
            # Horizontal scanline traversal
            offsets = list(range(0, plen, unit_size))
        else:
            # Vertical column-major traversal (step = row_bytes)
            offsets = []
            for col in range(0, row_bytes, unit_size):
                for row in range(height):
                    offsets.append(row * row_bytes + col)

        idx = 0
        total = len(offsets)
        while idx < total:
            off = offsets[idx]
            if prev_p[off : off + unit_size] == next_p[off : off + unit_size]:
                idx += 1
                continue

            # Compute signed relative skip in units from current `pos` to `off`
            delta_bytes = off - pos
            assert delta_bytes % unit_size == 0
            skip_units = delta_bytes // unit_size
            while skip_units > 32767 or skip_units < -32768:
                chunk_skip = 32767 if skip_units > 0 else -32768
                out.extend(struct.pack(op_fmt, -1))
                out.extend(struct.pack(">h", chunk_skip))
                pos += chunk_skip * unit_size
                skip_units -= chunk_skip

            # Check for contiguous run along `step` with identical unit value (RLE)
            unit_val = next_p[off : off + unit_size]
            rle_len = 1
            cur_off = off + step
            while (
                rle_len < max_rle
                and idx + rle_len < total
                and offsets[idx + rle_len] == cur_off
                and next_p[cur_off : cur_off + unit_size] == unit_val
                and prev_p[cur_off : cur_off + unit_size] != unit_val
            ):
                rle_len += 1
                cur_off += step

            if rle_len >= 3:
                out.extend(struct.pack(op_fmt, -rle_len))
                out.extend(struct.pack(">h", skip_units))
                out.extend(unit_val)
                pos = off + rle_len * step
                idx += rle_len
            else:
                lit_units = [unit_val]
                cur_off = off + step
                lit_len = 1
                while (
                    lit_len < max_lit
                    and idx + lit_len < total
                    and offsets[idx + lit_len] == cur_off
                    and prev_p[cur_off : cur_off + unit_size] != next_p[cur_off : cur_off + unit_size]
                ):
                    lit_units.append(next_p[cur_off : cur_off + unit_size])
                    lit_len += 1
                    cur_off += step
                out.extend(struct.pack(op_fmt, lit_len))
                out.extend(struct.pack(">h", skip_units))
                for u in lit_units:
                    out.extend(u)
                pos = off + lit_len * step
                idx += lit_len

        # Zero opcode terminates each plane
        out.extend(struct.pack(op_fmt, 0))

    return make_chunk(b"DLTA", bytes(out))


def encode_dlta_method8(prev_planes: list[bytes], next_planes: list[bytes]) -> bytes:
    """Encode NewTek ANIM-8 reverse-order bulk copy (odd word + longs + 52B MOVEM.L blocks)."""
    headers = bytearray()
    payload = bytearray()

    for prev_p, next_p in zip(prev_planes, next_planes):
        if prev_p == next_p:
            headers.extend(struct.pack(">III", 0, 0, 0))
            continue

        # Find bounding changed 16-bit word range [first_w .. last_w]
        n_words = len(next_p) // 2
        first_w = 0
        while first_w < n_words and prev_p[first_w * 2 : first_w * 2 + 2] == next_p[first_w * 2 : first_w * 2 + 2]:
            first_w += 1
        last_w = n_words - 1
        while last_w >= first_w and prev_p[last_w * 2 : last_w * 2 + 2] == next_p[last_w * 2 : last_w * 2 + 2]:
            last_w -= 1

        word_off = first_w
        word_cnt = last_w - first_w + 1
        high = word_cnt // 26  # 26 words = 52 bytes = 13 longs (MOVEM.L block)
        low = word_cnt % 26
        packed = (high << 16) | low
        headers.extend(struct.pack(">III", word_off, word_cnt, packed))

        # Write payload in reverse order matching decode_dlta_method8
        dst_end = (word_off + word_cnt) * 2
        if low & 1:
            dst_end -= 2
            payload.extend(next_p[dst_end : dst_end + 2])
        for _ in range((low & ~1) >> 1):
            dst_end -= 4
            payload.extend(next_p[dst_end : dst_end + 4])
        for _ in range(high):
            dst_end -= 52
            payload.extend(next_p[dst_end : dst_end + 52])

    return make_chunk(b"DLTA", bytes(headers) + bytes(payload))


def build_anim(
    frames_planes: list[list[bytes]],
    w: int,
    h: int,
    nplanes: int,
    cmap: list[tuple[int, int, int]],
    ops_per_frame: list[tuple[int, int]],
    interleave: int = 2,
    abstime: int = 30,
    crud: bytes | None = None,
    exercise_neg_skip: bool = False,
) -> bytes:
    """Assemble a complete FORM ANIM using NewTek's exact N-buffer + MakeFromPrev ring."""
    row_bytes = ((w + 15) // 16) * 2
    subforms = bytearray()

    # Frame 0: full BODY
    f0_body = (
        encode_bmhd(w, h, nplanes, masking=0, compression=1)
        + encode_cmap(cmap)
        + encode_anhd(0, w, h, abstime=0, reltime=1, interleave=0, bits=0)
        + encode_body(frames_planes[0], w, h, compression=1, masking=0)
    )
    subforms.extend(make_form(b"ILBM", f0_body))

    ring: list[list[bytes] | None] = [None] * interleave
    ring[0] = frames_planes[0]

    for fi in range(1, len(frames_planes)):
        slot = fi % interleave
        if 0 < fi < interleave:
            prev = ring[fi - 1]
            assert prev is not None
        else:
            prev = ring[slot]
            assert prev is not None
        target = frames_planes[fi]
        op, bits = ops_per_frame[fi - 1]
        if op == 5:
            dlta = encode_dlta_method5(prev, target, row_bytes, h)
        elif op == 7:
            dlta = encode_dlta_method7(prev, target, row_bytes, bits, exercise_neg_skip=(exercise_neg_skip and fi == 1))
        elif op == 8:
            dlta = encode_dlta_method8(prev, target)
        else:
            raise ValueError(f"Unsupported op {op}")

        anhd = encode_anhd(
            op, w, h,
            abstime=abstime if fi == 1 else 0,
            reltime=1,
            interleave=interleave,
            bits=bits,
        )
        subforms.extend(make_form(b"ILBM", anhd + dlta))
        ring[slot] = target

    data = make_form(b"ANIM", bytes(subforms))
    if crud:
        data += crud
    return data


# ---------------------------------------------------------------------------
# Hardware DVE Plane Packer (768x241x3 + Sprite 1 0x152D0683)
# ---------------------------------------------------------------------------

def build_dve_planes(x_grid: list[list[int]], y_map: list[int]) -> list[bytes]:
    """Pack a 240x180 xCode grid and 240-entry yMap into 3 768x241 bitplanes."""
    row_bytes = 96  # 768 / 8
    plane_size = row_bytes * 241
    p0 = bytearray(plane_size)
    p1 = bytearray(plane_size)
    p2 = bytearray(plane_size)

    # Plane 2: SPRITE1CTRL241 header + 241 4-byte (wa, wb) scanline pairs
    p2[0:4] = SPRITE1_CTRL_241
    for r in range(241):
        src_y = y_map[r - 1] if 1 <= r <= 240 else 0
        wa = (src_y & 0x0F) << 12
        wb = ((src_y >> 4) & 0x0F) << 12
        struct.pack_into(">HH", p2, 4 + 4 * r, wa, wb)

    # Plane 0 + Plane 1: active rows 1..240, active cells 3..182
    for row in range(DVE_GRID_HEIGHT):
        row_off = (row + 1) * row_bytes
        row_codes = x_grid[row]
        for c in range(DVE_GRID_WIDTH):
            xc = row_codes[c] & 0xFF
            n0 = xc & 0x0F
            n1 = (xc >> 4) & 0x0F
            cell = c + DVE_CELL_OFFSET
            b_idx = row_off + (cell >> 1)
            if (cell & 1) == 0:
                p0[b_idx] |= n0 << 4
                p1[b_idx] |= n1 << 4
            else:
                p0[b_idx] |= n0
                p1[b_idx] |= n1

    return [bytes(p0), bytes(p1), bytes(p2)]


# ---------------------------------------------------------------------------
# Original Synthetic Sample Builders (22 Reference Fixtures)
# ---------------------------------------------------------------------------

def _gray_cmap(n: int) -> list[tuple[int, int, int]]:
    if n <= 1:
        return [(0, 0, 0)]
    return [((i * 255) // (n - 1),) * 3 for i in range(n)]


def gen_01_ilbm_gradient() -> bytes:
    """Static ILBM ByteRun1 diagonal gradient using sub-range [2..13] in 4 planes."""
    w, h, np_ = 64, 48, 4
    buf = bytearray(w * h)
    for y in range(h):
        for x in range(w):
            t = (x / (w - 1) + y / (h - 1)) / 2.0
            buf[y * w + x] = 2 + int(round(t * 11))
    planes = chunky_to_planar(buf, w, h, np_)
    body = encode_bmhd(w, h, np_, masking=0, compression=1) + encode_cmap(_gray_cmap(16)) + encode_body(planes, w, h, 1, 0)
    return make_form(b"ILBM", body)


def gen_02_ilbm_uncompressed_mask() -> bytes:
    """Static uncompressed ILBM with masking=1 interleaved mask plane."""
    w, h, np_ = 64, 48, 4
    buf = bytearray(w * h)
    cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
    max_d = math.hypot(cx, cy)
    for y in range(h):
        for x in range(w):
            d = math.hypot(x - cx, y - cy) / max_d
            buf[y * w + x] = min(15, int(round(d * 15)))
    planes = chunky_to_planar(buf, w, h, np_)
    body = encode_bmhd(w, h, np_, masking=1, compression=0) + encode_cmap(_gray_cmap(16)) + encode_body(planes, w, h, 0, 1)
    return make_form(b"ILBM", body)


def gen_03_anim5_1bp_wipe() -> bytes:
    w, h, np_, nframes = 64, 48, 1, 9
    frames = []
    for i in range(nframes):
        cut = int(round(i * w / (nframes - 1)))
        buf = bytearray(w * h)
        for y in range(h):
            for x in range(cut):
                buf[y * w + x] = 1
        frames.append(chunky_to_planar(buf, w, h, np_))
    return build_anim(frames, w, h, np_, [(0, 0, 0), (255, 255, 255)], [(5, 0)] * (nframes - 1), interleave=2, abstime=30)


def gen_04_anim5_2bp_silhouette() -> bytes:
    """2-plane silhouette: 0=A, 1=black silhouette bar, 2=B."""
    w, h, np_, nframes = 64, 48, 2, 9
    bar_w = 10
    frames = []
    for i in range(nframes):
        buf = bytearray(w * h)
        if i == nframes - 1:
            buf[:] = b"\x02" * (w * h)
        elif i > 0:
            edge = int(round(i * (w + bar_w) / (nframes - 1)))
            for y in range(h):
                for x in range(w):
                    if x < edge - bar_w:
                        buf[y * w + x] = 2
                    elif x < edge:
                        buf[y * w + x] = 1
        frames.append(chunky_to_planar(buf, w, h, np_))
    return build_anim(frames, w, h, np_, _gray_cmap(4), [(5, 0)] * (nframes - 1), interleave=2, abstime=36)


def gen_05_anim5_3bp_submax_matte() -> bytes:
    """3-plane matte using all values 0..5 out of 0..7 (tests effective_max normalization)."""
    w, h, np_, nframes = 64, 48, 3, 7
    frames = []
    for i in range(nframes):
        buf = bytearray(w * h)
        if i == nframes - 1:
            buf[:] = b"\x05" * (w * h)
        elif i > 0:
            t = i / (nframes - 1)
            for y in range(h):
                for x in range(w):
                    # 6 diagonal bands spanning values 0..5 simultaneously on mid frames
                    phase = (x / (w - 1) + y / (h - 1)) / 2.0
                    val = int(round(max(0.0, min(1.0, t * 1.8 - phase * 0.8)) * 5))
                    buf[y * w + x] = val
        frames.append(chunky_to_planar(buf, w, h, np_))
    return build_anim(frames, w, h, np_, _gray_cmap(8), [(5, 0)] * (nframes - 1), interleave=2, abstime=30)


def _gen_anim7_1bp(bits: int, horizontal_wipe: bool, exercise_neg_skip: bool = False) -> bytes:
    w, h, np_, nframes = 64, 48, 1, 9
    frames = []
    for i in range(nframes):
        buf = bytearray(w * h)
        if horizontal_wipe:
            cut = int(round(i * w / (nframes - 1)))
            for y in range(h):
                for x in range(cut):
                    buf[y * w + x] = 1
        else:
            cut = int(round(i * h / (nframes - 1)))
            for y in range(cut):
                for x in range(w):
                    buf[y * w + x] = 1
        frames.append(chunky_to_planar(buf, w, h, np_))
    return build_anim(
        frames, w, h, np_, [(0, 0, 0), (255, 255, 255)],
        [(7, bits)] * (nframes - 1), interleave=2, abstime=30,
        exercise_neg_skip=exercise_neg_skip,
    )


def _gen_anim7_2bp_silhouette(bits: int, pattern: str) -> bytes:
    w, h, np_, nframes = 64, 48, 2, 9
    frames = []
    for i in range(nframes):
        buf = bytearray(w * h)
        if i == nframes - 1:
            buf[:] = b"\x02" * (w * h)
        elif i > 0:
            t = i / (nframes - 1)
            for y in range(h):
                for x in range(w):
                    if pattern == "diag":
                        pos = (x / w + y / h) / 2.0
                        if pos < t - 0.14:
                            buf[y * w + x] = 2
                        elif pos < t + 0.04:
                            buf[y * w + x] = 1
                    elif pattern == "center":
                        dist = abs(x - w / 2) / (w / 2)
                        if dist < t - 0.15:
                            buf[y * w + x] = 2
                        elif dist < t + 0.05:
                            buf[y * w + x] = 1
                    else:  # right-to-left
                        pos = 1.0 - x / w
                        if pos < t - 0.14:
                            buf[y * w + x] = 2
                        elif pos < t + 0.04:
                            buf[y * w + x] = 1
        frames.append(chunky_to_planar(buf, w, h, np_))
    return build_anim(frames, w, h, np_, _gray_cmap(4), [(7, bits)] * (nframes - 1), interleave=2, abstime=36)


def gen_10_anim7_bh_4buf() -> bytes:
    """ANIM-7 Byte Horizontal (0x40) with 4-buffer ring interleave & MakeFromPrev."""
    w, h, np_, nframes = 64, 48, 4, 10
    frames = []
    for i in range(nframes):
        buf = bytearray(w * h)
        if i == nframes - 1:
            buf[:] = b"\x0f" * (w * h)
        elif i > 0:
            t = i / (nframes - 1)
            for y in range(h):
                for x in range(w):
                    # Soft vertical curtain dissolving bottom-up
                    v = int(round(max(0.0, min(1.0, t * 1.4 - (1.0 - y / (h - 1)) * 0.4)) * 15))
                    buf[y * w + x] = v
        frames.append(chunky_to_planar(buf, w, h, np_))
    return build_anim(frames, w, h, np_, _gray_cmap(16), [(7, 0x40)] * (nframes - 1), interleave=4, abstime=40)


def gen_12_anim8_bulk_6buf() -> bytes:
    """ANIM-8 (op=8) with 6-buffer interleave exercising 52B MOVEM.L blocks, longs, and odd word."""
    # Width 96 -> row_bytes = 12 -> plane_size = 576 bytes (11 * 52 + 4 bytes).
    # Changing an odd word count >= 27 words exercises high>=1 (52B), longs, AND odd tail word!
    w, h, np_, nframes = 96, 48, 4, 10
    frames = []
    for i in range(nframes):
        buf = bytearray(w * h)
        if i == nframes - 1:
            buf[:] = b"\x0f" * (w * h)
        elif i > 0:
            t = i / (nframes - 1)
            cut_y = max(6, int(round(t * h)))
            for y in range(cut_y):
                for x in range(w):
                    if i == 1 and y == cut_y - 1 and x >= w - 16:
                        continue
                    phase = y / max(h - 1, 1)
                    buf[y * w + x] = int(round(max(0.0, min(1.0, t * 1.6 - phase * 0.7)) * 15))
        frames.append(chunky_to_planar(buf, w, h, np_))
    return build_anim(frames, w, h, np_, _gray_cmap(16), [(8, 0)] * (nframes - 1), interleave=6, abstime=40)


def gen_13_color_alpha_4plus4() -> bytes:
    """8-plane 4+4 color+alpha overlay (16x16 repeated CMAP blocks, mixed op7+op8)."""
    w, h, np_, nframes = 64, 48, 8, 11
    # 16 base colors, each repeated 16 times across low nibble (alpha 0..15)
    base_colors = [
        (0, 0, 0), (255, 215, 0), (255, 165, 0), (255, 95, 20),
        (255, 240, 120), (255, 255, 255), (200, 230, 255), (120, 190, 255),
        (255, 120, 200), (220, 80, 255), (120, 255, 180), (255, 255, 180),
        (240, 180, 40), (255, 140, 60), (255, 200, 100), (255, 255, 255),
    ]
    cmap: list[tuple[int, int, int]] = []
    for c in base_colors:
        cmap.extend([c] * 16)

    cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
    max_r = math.hypot(cx, cy)
    frames = []
    for i in range(nframes):
        buf = bytearray(w * h)
        if 0 < i < nframes - 1:
            # Peak brightness at frame 5 (halfway)
            peak = 1.0 - abs(i - 5) / 5.0
            for y in range(h):
                for x in range(w):
                    dist = math.hypot(x - cx, y - cy) / max_r
                    intensity = max(0.0, min(1.0, peak * 1.9 - dist * 0.9))
                    a4 = int(round(intensity * 15))
                    if a4 > 0:
                        color_idx = 5 if a4 >= 13 else (1 if a4 >= 8 else 2)
                        buf[y * w + x] = (color_idx << 4) | a4
        frames.append(chunky_to_planar(buf, w, h, np_))
    ops = [(7, 0x10) if (i % 2 == 1) else (8, 0) for i in range(1, nframes)]
    return build_anim(frames, w, h, np_, cmap, ops, interleave=4, abstime=44)


def gen_14_aga_color_overlay_6bp() -> bytes:
    """6-bitplane (64-color) AGA palette color overlay wipe (bg=0 -> reveal=1, rainbow bar=2..63)."""
    w, h, np_, nframes = 64, 48, 6, 9
    cmap = [(0, 0, 0), (0, 0, 0)]
    for i in range(2, 64):
        hue = (i - 2) / 62.0
        r = int(127.5 + 127.5 * math.sin(hue * 2 * math.pi))
        g = int(127.5 + 127.5 * math.sin(hue * 2 * math.pi + 2.094))
        b = int(127.5 + 127.5 * math.sin(hue * 2 * math.pi + 4.188))
        cmap.append((r, g, b))

    bar_w = 14
    frames = []
    for i in range(nframes):
        buf = bytearray(w * h)
        if i == nframes - 1:
            buf[:] = b"\x01" * (w * h)
        elif i > 0:
            edge = int(round(i * (w + bar_w) / (nframes - 1)))
            for y in range(h):
                for x in range(w):
                    if x < edge - bar_w:
                        buf[y * w + x] = 1
                    elif x < edge:
                        buf[y * w + x] = 2 + ((x + y) % 62)
        frames.append(chunky_to_planar(buf, w, h, np_))
    return build_anim(frames, w, h, np_, cmap, [(7, 0x11)] * (nframes - 1), interleave=2, abstime=36)


def gen_15a_keyed_glass_3bp() -> bytes:
    """3-bitplane translucent glass bar wipe (bg=0, reveal=1, flat CMAP, glass=2..7)."""
    w, h, np_, nframes = 64, 48, 3, 9
    cmap = [(17, 17, 17)] * 8  # Flat CMAP triggers translucent glass highlight mode
    frames = []
    for i in range(nframes):
        buf = bytearray(w * h)
        if i == nframes - 1:
            buf[:] = b"\x01" * (w * h)
        elif i > 0:
            t = i / (nframes - 1)
            for y in range(h):
                for x in range(w):
                    diag = (x / w + y / h) / 2.0
                    d = diag - t
                    if d < -0.10:
                        buf[y * w + x] = 1
                    elif d <= 0.10:
                        sheen = 1.0 - abs(d) / 0.10
                        buf[y * w + x] = 2 + int(round(sheen * 5))
        frames.append(chunky_to_planar(buf, w, h, np_))
    return build_anim(frames, w, h, np_, cmap, [(7, 0x40)] * (nframes - 1), interleave=2, abstime=36)


def gen_15b_keyed_cmap_4bp() -> bytes:
    """4-bitplane CMAP keyed overlay wipe (bg=0, reveal=1, red/white/blue stripes=2..5)."""
    w, h, np_, nframes = 64, 48, 4, 9
    cmap = [
        (0, 0, 0), (0, 2, 0), (220, 20, 30), (240, 240, 240), (20, 60, 220), (240, 200, 30),
    ] + [(0, 0, 0)] * 10
    bar_w = 16
    frames = []
    for i in range(nframes):
        buf = bytearray(w * h)
        if i == nframes - 1:
            buf[:] = b"\x01" * (w * h)
        elif i > 0:
            edge = int(round(i * (w + bar_w) / (nframes - 1)))
            for y in range(h):
                for x in range(w):
                    if x < edge - bar_w:
                        buf[y * w + x] = 1
                    elif x < edge:
                        buf[y * w + x] = 2 + ((y // 6) % 4)
        frames.append(chunky_to_planar(buf, w, h, np_))
    return build_anim(frames, w, h, np_, cmap, [(7, 0x10)] * (nframes - 1), interleave=2, abstime=36)


def gen_16_flash_flare_4bp() -> bytes:
    """4-bitplane white flash-flare transition (starts 0, peaks to full white at f5, ends 0)."""
    w, h, np_, nframes = 64, 48, 4, 11
    cmap = [(255, 255, 255)] * 16
    cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
    max_r = math.hypot(cx, cy)
    frames = []
    for i in range(nframes):
        buf = bytearray(w * h)
        if i == 5:
            buf[:] = b"\x0f" * (w * h)
        elif 0 < i < nframes - 1:
            peak = 1.0 - abs(i - 5) / 5.0
            for y in range(h):
                for x in range(w):
                    d = math.hypot(x - cx, y - cy) / max_r
                    val = int(round(max(0.0, min(1.0, peak * 1.8 - d * 0.8)) * 15))
                    buf[y * w + x] = val
        frames.append(chunky_to_planar(buf, w, h, np_))
    return build_anim(frames, w, h, np_, cmap, [(5, 0)] * (nframes - 1), interleave=2, abstime=33)


def gen_17a_luma_snow_loop() -> bytes:
    """2-bitplane looping white luma overlay (snowflakes) with CrUD TagLoopAnims=1."""
    w, h, np_, nframes = 64, 48, 2, 10
    cmap = [(255, 255, 252), (255, 255, 253), (255, 255, 254), (255, 255, 255)]
    flakes = [(5, 3, 3), (18, 12, 2), (31, 7, 3), (44, 20, 1), (56, 35, 3), (11, 29, 2), (39, 41, 3), (25, 17, 1)]
    frames = []
    for i in range(nframes):
        buf = bytearray(w * h)
        for fx, fy, v in flakes:
            x = (fx + i) % w
            y = (fy + i * 4) % h
            buf[y * w + x] = v
        frames.append(chunky_to_planar(buf, w, h, np_))
    return build_anim(
        frames, w, h, np_, cmap, [(5, 0)] * (nframes - 1),
        interleave=2, abstime=30, crud=encode_crud(is_looping=True, has_latch=False),
    )


def gen_17b_vhs_dropouts_latch() -> bytes:
    """2-bitplane VHS dropouts with x=0 latch column (v=3), white streaks (v=1), black speckles (v=2)."""
    w, h, np_, nframes = 64, 48, 2, 10
    cmap = [(119, 119, 102), (221, 255, 187), (119, 136, 119), (0, 204, 204)]
    frames = []
    for i in range(nframes):
        buf = bytearray(w * h)
        # Off-screen x=0 Video Toaster video-latch control strip (v=3 on every scanline)
        for y in range(h):
            buf[y * w] = 3
        # Horizontal VHS dropout streak alternating white (v=1) and black (v=2)
        streak_y = (8 + i * 3) % (h - 8)
        for x in range(8, w - 8):
            buf[streak_y * w + x] = 1 if (x % 4 != 0) else 2
        # Bottom tracking-noise band peaking around frame 5
        band_h = 8 if 3 <= i <= 6 else 2
        for y in range(h - band_h, h):
            for x in range(1, w):
                if (x + y + i) % 3 == 0:
                    buf[y * w + x] = 1
                elif (x + y + i) % 7 == 0:
                    buf[y * w + x] = 2
        frames.append(chunky_to_planar(buf, w, h, np_))
    return build_anim(
        frames, w, h, np_, cmap, [(5, 0)] * (nframes - 1),
        interleave=2, abstime=30, crud=encode_crud(is_looping=True, has_latch=True),
    )


def gen_18_dve_in_shadow_smpte() -> bytes:
    """768x241x3 Hardware DVE In: SMPTE bars (16..23) -> zooming warped card + drop shadow (1..7)."""
    nframes = 13
    frames = []
    ident_y = list(range(DVE_GRID_HEIGHT))

    for i in range(nframes):
        x_grid = [[0] * DVE_GRID_WIDTH for _ in range(DVE_GRID_HEIGHT)]
        y_map = list(ident_y)

        if i == 0:
            pass  # Full background (Video A)
        elif i in (1, 2):
            # Synthetic SMPTE color bars drop in from top (codes 22..16 + black 23 bottom strip)
            drop_h = 120 if i == 1 else 240
            bar_codes = [22, 21, 20, 19, 18, 17, 16]
            for row in range(drop_h):
                if row < 180:
                    for c in range(DVE_GRID_WIDTH):
                        x_grid[row][c] = bar_codes[min((c * 7) // DVE_GRID_WIDTH, 6)]
                else:
                    for c in range(DVE_GRID_WIDTH):
                        x_grid[row][c] = 23 if (c % 50) >= 25 else 16
        elif i == nframes - 1:
            # Identity full-screen Video B
            for row in range(DVE_GRID_HEIGHT):
                for c in range(DVE_GRID_WIDTH):
                    x_grid[row][c] = DVE_X_ORIGIN - c
        else:
            # Zooming Video B card from center with feathered drop shadow (1..7)
            t = (i - 2) / (nframes - 3)
            scale = 0.25 + 0.75 * t
            card_w = max(8, int(round(DVE_GRID_WIDTH * scale)))
            card_h = max(8, int(round(DVE_GRID_HEIGHT * scale)))
            x0 = (DVE_GRID_WIDTH - card_w) // 2
            y0 = (DVE_GRID_HEIGHT - card_h) // 2
            sh_dx, sh_dy = 6, 8

            # Drop shadow first (1..7, feathered on outer 2px border)
            for row in range(max(0, y0 + sh_dy), min(DVE_GRID_HEIGHT, y0 + card_h + sh_dy)):
                for c in range(max(0, x0 + sh_dx), min(DVE_GRID_WIDTH, x0 + card_w + sh_dx)):
                    edge_d = min(
                        c - (x0 + sh_dx),
                        (x0 + card_w + sh_dx - 1) - c,
                        row - (y0 + sh_dy),
                        (y0 + card_h + sh_dy - 1) - row,
                    )
                    x_grid[row][c] = 7 if edge_d >= 2 else (4 if edge_d == 1 else 2)

            # Warped Video B card
            for row in range(y0, y0 + card_h):
                src_y = int(round((row - y0) * (DVE_GRID_HEIGHT - 1) / max(card_h - 1, 1)))
                y_map[row] = src_y
                for c in range(x0, x0 + card_w):
                    u = int(round((c - x0) * (DVE_GRID_WIDTH - 1) / max(card_w - 1, 1)))
                    x_grid[row][c] = DVE_X_ORIGIN - u

        frames.append(build_dve_planes(x_grid, y_map))

    return build_anim(frames, 768, 241, 3, _gray_cmap(8), [(5, 0)] * (nframes - 1), interleave=2, abstime=39)


def gen_19a_dve_out() -> bytes:
    """768x241x3 Hardware DVE Out: Video A splits into 4 horizontal slats sliding off left/right."""
    nframes = 11
    frames = []
    ident_y = list(range(DVE_GRID_HEIGHT))

    for i in range(nframes):
        x_grid = [[0] * DVE_GRID_WIDTH for _ in range(DVE_GRID_HEIGHT)]
        if i < nframes - 1:
            shift = int(round(i * DVE_GRID_WIDTH / (nframes - 1)))
            for row in range(DVE_GRID_HEIGHT):
                band = row // 60
                direction = 1 if (band & 1) == 0 else -1
                dx = direction * shift
                for c in range(DVE_GRID_WIDTH):
                    src_u = c - dx
                    if 0 <= src_u < DVE_GRID_WIDTH:
                        x_grid[row][c] = DVE_X_ORIGIN - src_u
        frames.append(build_dve_planes(x_grid, ident_y))

    return build_anim(frames, 768, 241, 3, _gray_cmap(8), [(5, 0)] * (nframes - 1), interleave=2, abstime=33)


def gen_19b_dve_glitch_skew() -> bytes:
    """768x241x3 Hardware DVE Glitch (non-rolling bottom skew + CrUD TagLoopAnims=1)."""
    nframes = 11
    frames = []
    ident_y = list(range(DVE_GRID_HEIGHT))

    for i in range(nframes):
        x_grid = [[DVE_X_ORIGIN - c for c in range(DVE_GRID_WIDTH)] for _ in range(DVE_GRID_HEIGHT)]
        # Oscillating VHS flagging on the bottom 48 scanlines
        amp = int(round(math.sin(i * math.pi / 3.0) * 8))
        for row in range(192, DVE_GRID_HEIGHT):
            frac = (row - 192) / 48.0
            shift = int(round(amp * frac))
            for c in range(DVE_GRID_WIDTH):
                u = max(0, min(DVE_GRID_WIDTH - 1, c - shift))
                x_grid[row][c] = DVE_X_ORIGIN - u
        frames.append(build_dve_planes(x_grid, ident_y))

    return build_anim(
        frames, 768, 241, 3, _gray_cmap(8), [(5, 0)] * (nframes - 1),
        interleave=2, abstime=33, crud=encode_crud(is_looping=True, has_latch=False),
    )


SAMPLES = [
    ("01_ilbm_gradient.ilbm", gen_01_ilbm_gradient),
    ("02_ilbm_uncompressed_mask.ilbm", gen_02_ilbm_uncompressed_mask),
    ("03_anim5_1bp_wipe.anim", gen_03_anim5_1bp_wipe),
    ("04_anim5_2bp_silhouette.anim", gen_04_anim5_2bp_silhouette),
    ("05_anim5_3bp_submax_matte.anim", gen_05_anim5_3bp_submax_matte),
    ("06_anim7_wh_0x00.anim", lambda: _gen_anim7_1bp(0x00, True, exercise_neg_skip=True)),
    ("07_anim7_lh_0x01.anim", lambda: _gen_anim7_1bp(0x01, False)),
    ("08_anim7_wv_0x10.anim", lambda: _gen_anim7_2bp_silhouette(0x10, "diag")),
    ("09_anim7_lv_0x11.anim", lambda: _gen_anim7_2bp_silhouette(0x11, "center")),
    ("10_anim7_bh_0x40_4buf.anim", gen_10_anim7_bh_4buf),
    ("11_anim7_bv_0x50.anim", lambda: _gen_anim7_2bp_silhouette(0x50, "rtl")),
    ("12_anim8_bulk_6buf.anim", gen_12_anim8_bulk_6buf),
    ("13_color_alpha_4plus4.anim", gen_13_color_alpha_4plus4),
    ("14_aga_color_overlay_6bp.anim", gen_14_aga_color_overlay_6bp),
    ("15a_keyed_glass_3bp.anim", gen_15a_keyed_glass_3bp),
    ("15b_keyed_cmap_4bp.anim", gen_15b_keyed_cmap_4bp),
    ("16_flash_flare_4bp.anim", gen_16_flash_flare_4bp),
    ("17a_luma_snow_loop.anim", gen_17a_luma_snow_loop),
    ("17b_vhs_dropouts_latch.anim", gen_17b_vhs_dropouts_latch),
    ("18_dve_in_shadow_smpte.anim", gen_18_dve_in_shadow_smpte),
    ("19a_dve_out.anim", gen_19a_dve_out),
    ("19b_dve_glitch_skew.anim", gen_19b_dve_glitch_skew),
]


def generate_all(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    total_bytes = 0
    for filename, builder in SAMPLES:
        blob = builder()
        dest = out_dir / filename
        dest.write_bytes(blob)
        total_bytes += len(blob)
        print(f"  wrote {filename:32s} ({len(blob):6d} bytes)")
    print(f"Generated {len(SAMPLES)} reference samples ({total_bytes / 1024:.1f} KB total) in {out_dir}")


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "samples"
    generate_all(target)

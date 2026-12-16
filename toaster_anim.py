"""
Canonical Pure-Python Decoder for Amiga Video Toaster IFF ANIM / ILBM Effects.

Zero third-party dependencies (Python 3.10+ standard library only).

Supports every Video Toaster container, codec, ring-buffer topology, metadata
tag, and rendering mode observed across Video Toaster 2.0 / 3.1 / 4000:

  Containers & Chunks:
    - FORM ANIM (multi-frame delta animations)
    - FORM ILBM (standalone static dissolve gradient maps)
    - BMHD (compression 0 uncompressed & 1 ByteRun1; masking 0 & 1 interleaved mask)
    - CMAP (RGB palette), ANHD (operation, interleave, bits, abstime, reltime)
    - BODY, DLTA, and trailing FORM CrUD / TAGS (TagLoopAnims, TagLatchAM/BM)

  Ring-Buffer Interleave:
    - Arbitrary N-buffer depth from raw_frames[1].ANHD.interleave (0 -> 2; up to 10+)
    - NewTek MakeFromPrev initialization on frames 1..N-1

  Delta Codecs:
    - Method 5 (op=5): Jim Kent byte vertical delta with column skips
    - Method 7 (op=7): NewTek proprietary ANIM-7, all 6 ANHD.bits variants:
        0x00 (WH), 0x01 (LH), 0x10 (WV), 0x11 (LV), 0x40 (BH), 0x50 (BV)
    - Method 8 (op=8): NewTek reverse-order bulk MOVEM.L (52-byte) block copy

  Rendering Modes:
    - Static ILBM normalized [min..max] gradient dissolve sweep
    - 1-bitplane hard matte & multi-plane soft matte (with effective-max normalization)
    - 2-bitplane silhouette wipes (A / B / black silhouette)
    - 2-bitplane luma overlays & VHS dropouts (with x=0 video-latch column handling)
    - 3/4-bitplane keyed wipes (translucent glass highlight vs. CMAP graphic)
    - 3/4-bitplane white flash-flare overlays (peak-frame cut)
    - 4-bitplane graphic/HUD overlays (CMAP opaque/soft or white soft)
    - 5-8 bitplane AGA palette color overlays
    - 8-bitplane 4+4 color+alpha overlays (16x16 repeated CMAP blocks)
    - 3-bitplane Hardware DVE warps (768x241x3 with Amiga Sprite 1 header 0x152D0683,
      per-scanline vertical srcY, 4px-cell xCode, drop shadows 1..7, SMPTE 16..23)

CLI usage:
    python3 toaster_anim.py samples/18_dve_in_shadow_smpte.anim
    python3 toaster_anim.py samples/13_color_alpha_4plus4.anim --ppm-dir /tmp/out
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
import struct
import sys


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DVE_GRID_WIDTH = 180   # Active NTSC cells: 3..182 of 192 (4px/cell = 720px)
DVE_GRID_HEIGHT = 240  # Active NTSC rows: 1..240 of 241
DVE_CELL_OFFSET = 3    # First active cell in the 768px (192-cell) scanline
DVE_X_ORIGIN = 250     # Identity xCode on left edge (counts down 250..70)
SPRITE1_CTRL_241 = b"\x15\x2d\x06\x83"  # Amiga SPRITE1CTRL241 header in Plane 2

# Hardware DVE xCode 16..23 -> SMPTE EG 1-1990 75% color bars + black matte.
SMPTE_MATTE_COLORS: tuple[tuple[int, int, int], ...] = (
    (0, 0, 191),      # 16: 75% Blue
    (191, 0, 0),      # 17: 75% Red
    (191, 0, 191),    # 18: 75% Magenta
    (0, 191, 0),      # 19: 75% Green
    (0, 191, 191),    # 20: 75% Cyan
    (191, 191, 0),    # 21: 75% Yellow
    (191, 191, 191),  # 22: 75% White / Grey
    (0, 0, 0),        # 23: Black matte
)

ANIM7_MODE_NAMES: dict[int, str] = {
    0x00: "WH",
    0x01: "LH",
    0x10: "WV",
    0x11: "LV",
    0x40: "BH",
    0x50: "BV",
}


# ---------------------------------------------------------------------------
# Data Types
# ---------------------------------------------------------------------------

class RenderMode(str, Enum):
    MATTE = "matte"
    GRADIENT = "gradient"
    SILHOUETTE = "silhouette"
    LUMA_OVERLAY = "luma_overlay"
    DROPOUTS = "dropouts"
    KEYED_GLASS = "keyed_glass"
    KEYED_CMAP = "keyed_cmap"
    FLASH_FLARE = "flash_flare"
    COLOR_OVERLAY = "color_overlay"
    COLOR_ALPHA_4PLUS4 = "color_alpha_4plus4"
    DVE = "dve"


class DVEMode(str, Enum):
    IN = "in"          # Warps B (to) over A (from)
    OUT = "out"        # Warps A (from) over B (to)
    GLITCH = "glitch"  # Warps video in-place (rolling cut or non-rolling crossfade)


@dataclass(frozen=True)
class BMHD:
    width: int
    height: int
    x: int
    y: int
    num_planes: int
    masking: int
    compression: int
    transparent_color: int
    x_aspect: int
    y_aspect: int
    page_width: int
    page_height: int

    @property
    def row_bytes(self) -> int:
        # Amiga bitplane scanlines are padded to 16-bit word boundaries.
        return ((self.width + 15) // 16) * 2


@dataclass(frozen=True)
class ANHD:
    operation: int
    mask: int
    w: int
    h: int
    x: int
    y: int
    abstime: int
    reltime: int
    interleave: int
    bits: int


@dataclass(frozen=True)
class CrUDTags:
    is_looping: bool = False     # TagLoopAnims (0x80000011 != 0)
    has_latch: bool = False      # TagLatchAM/BM (0x80000038 / 0x80000039 != 0)
    is_interlaced: bool = False  # TagInterlaced (0x80000041 != 0)
    slow_fcount: int = 0         # TagSlowFCount (0x80000057): fields/frame at Slow
    med_fcount: int = 0          # TagMedFCount (0x80000058): fields/frame at Med
    fast_fcount: int = 0         # TagFastFCount (0x80000059): fields/frame at Fast


@dataclass(frozen=True)
class DVEFrame:
    width: int
    height: int
    x_code: bytes        # 180 * 240 bytes (row-major)
    y_map: bytes         # 240 bytes (one srcY per scanline 0..239)
    mode: DVEMode
    swap_to: bool        # Rolling DVEGlitch: False = from, True = to
    use_crossfade: bool  # Non-rolling DVEGlitch (e.g. bottom skew): crossfade from->to
    crossfade: int       # 0..255 crossfade weight when use_crossfade is True


@dataclass(frozen=True)
class DecodedFrame:
    width: int
    height: int
    alpha: bytearray | None = None         # 1 byte/px (0=A .. 255=B)
    silhouette: bytearray | None = None    # 1 byte/px (255=black silhouette)
    overlay_rgba: bytearray | None = None  # 4 bytes/px non-premultiplied RGBA
    dve: DVEFrame | None = None            # Set when RenderMode.DVE


# ---------------------------------------------------------------------------
# IFF Chunk Parsing & CrUD Metadata
# ---------------------------------------------------------------------------

def word_align(offset: int) -> int:
    """IFF chunks are padded to even byte boundaries."""
    return (offset + 1) & ~1


def read_chunk_header(data: bytes | memoryview, offset: int) -> tuple[bytes | None, int, int]:
    """Read a 4-byte chunk ID and 4-byte big-endian payload length."""
    if offset + 8 > len(data):
        return None, 0, offset
    chunk_id = bytes(data[offset : offset + 4])
    (chunk_size,) = struct.unpack_from(">I", data, offset + 4)
    return chunk_id, chunk_size, offset + 8


def parse_bmhd(data: bytes | memoryview, offset: int, size: int) -> BMHD:
    if size < 20 or offset + 20 > len(data):
        raise ValueError("Truncated BMHD chunk")
    (w, h, x, y, nplanes, masking, comp, _pad, trans, xasp, yasp, pw, ph) = struct.unpack_from(
        ">HHhhBBBBHBBhh", data, offset
    )
    return BMHD(
        width=w,
        height=h,
        x=x,
        y=y,
        num_planes=nplanes,
        masking=masking,
        compression=comp,
        transparent_color=trans,
        x_aspect=xasp,
        y_aspect=yasp,
        page_width=pw,
        page_height=ph,
    )


def parse_anhd(data: bytes | memoryview, offset: int, size: int) -> ANHD:
    if size < 10 or offset + 10 > len(data):
        return ANHD(0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
    op, mask, w, h, x, y = struct.unpack_from(">BBHHhh", data, offset)
    abstime = reltime = interleave = bits = 0
    if size >= 18 and offset + 18 <= len(data):
        abstime, reltime = struct.unpack_from(">II", data, offset + 10)
    if size >= 19 and offset + 19 <= len(data):
        interleave = data[offset + 18]
    if size >= 24 and offset + 24 <= len(data):
        (bits,) = struct.unpack_from(">I", data, offset + 20)
    return ANHD(op, mask, w, h, x, y, abstime, reltime, interleave, bits)


def parse_cmap(data: bytes | memoryview) -> list[tuple[int, int, int]]:
    count = len(data) // 3
    return [(data[i * 3], data[i * 3 + 1], data[i * 3 + 2]) for i in range(count)]


def parse_crud_tags(data: bytes | memoryview) -> CrUDTags:
    """Scan top-level IFF FORMs for NewTek's trailing FORM CrUD / TAGS chunk."""
    is_looping = False
    has_latch = False
    is_interlaced = False
    slow_fc = 0
    med_fc = 0
    fast_fc = 0
    offset = 0
    n = len(data)

    while offset + 8 <= n:
        chunk_id, chunk_size, data_off = read_chunk_header(data, offset)
        if chunk_id is None:
            break
        if chunk_id == b"FORM" and data_off + 4 <= n and bytes(data[data_off : data_off + 4]) == b"CrUD":
            sub_off = data_off + 4
            sub_end = min(n, data_off + chunk_size)
            while sub_off + 8 <= sub_end:
                sc_id, sc_size, sc_data = read_chunk_header(data, sub_off)
                if sc_id is None:
                    break
                if sc_id == b"TAGS":
                    t_off = sc_data
                    t_end = min(sub_end, sc_data + sc_size)
                    while t_off + 8 <= t_end:
                        tid, tval = struct.unpack_from(">II", data, t_off)
                        if tid == 0:
                            break
                        if tid & 0x80000000:
                            tag_num = tid & 0xFFFF
                            if tag_num == 0x0011 and tval != 0:  # TagLoopAnims
                                is_looping = True
                            elif tag_num in (0x0038, 0x0039) and tval != 0:  # TagLatchAM / TagLatchBM
                                has_latch = True
                            elif tag_num == 0x0041 and tval != 0:  # TagInterlaced
                                is_interlaced = True
                            elif tag_num == 0x0057:  # TagSlowFCount
                                slow_fc = tval
                            elif tag_num == 0x0058:  # TagMedFCount
                                med_fc = tval
                            elif tag_num == 0x0059:  # TagFastFCount
                                fast_fc = tval
                            t_off += 8
                        else:
                            # Inline variable-length tag payload (tval = byte length).
                            t_off += 8 + word_align(tval)
                sub_off = word_align(sc_data + sc_size)
        offset = word_align(data_off + chunk_size)

    return CrUDTags(
        is_looping=is_looping,
        has_latch=has_latch,
        is_interlaced=is_interlaced,
        slow_fcount=slow_fc,
        med_fcount=med_fc,
        fast_fcount=fast_fc,
    )


def is_looping_file(path: str | Path) -> bool:
    """Fast check for NewTek TagLoopAnims without decoding animation bitplanes."""
    try:
        data = Path(path).read_bytes()
    except OSError:
        return False
    return parse_crud_tags(data).is_looping


# ---------------------------------------------------------------------------
# ILBM BODY Decompression & Planar-to-Chunky Conversion
# ---------------------------------------------------------------------------

def unpack_byterun1(data: bytes | memoryview, offset: int, unpacked_size: int) -> tuple[bytearray, int]:
    """Decompress PackBits / ByteRun1 until unpacked_size bytes are produced."""
    out = bytearray()
    i = offset
    n = len(data)
    while len(out) < unpacked_size and i < n:
        b = data[i]
        i += 1
        if b <= 127:
            count = b + 1
            out.extend(data[i : i + count])
            i += count
        elif b > 128:
            count = 257 - b
            if i < n:
                out.extend(bytes([data[i]]) * count)
                i += 1
        # b == 128 is a no-op per the EA IFF-ILBM specification.
    if len(out) < unpacked_size:
        out.extend(b"\x00" * (unpacked_size - len(out)))
    return out[:unpacked_size], i


def decode_body(body_data: bytes | memoryview, bmhd: BMHD) -> list[bytearray]:
    """Decode an ILBM BODY into separate contiguous Amiga bitplane buffers."""
    row_bytes = bmhd.row_bytes
    plane_size = row_bytes * bmhd.height
    planes = [bytearray(plane_size) for _ in range(bmhd.num_planes)]

    src = 0
    if bmhd.compression == 1:
        for y in range(bmhd.height):
            dst_off = y * row_bytes
            for p in range(bmhd.num_planes):
                row, src = unpack_byterun1(body_data, src, row_bytes)
                planes[p][dst_off : dst_off + row_bytes] = row
            if bmhd.masking == 1:
                _, src = unpack_byterun1(body_data, src, row_bytes)
    elif bmhd.compression == 0:
        for y in range(bmhd.height):
            dst_off = y * row_bytes
            for p in range(bmhd.num_planes):
                planes[p][dst_off : dst_off + row_bytes] = body_data[src : src + row_bytes]
                src += row_bytes
            if bmhd.masking == 1:
                src += row_bytes
    else:
        raise ValueError(f"Unsupported BMHD compression: {bmhd.compression}")

    return planes


def planar_to_chunky(planes: list[bytearray], width: int, height: int, num_planes: int) -> bytearray:
    """Convert Amiga bitplanes into a row-major chunky bytearray (1 byte per pixel)."""
    if num_planes > 8:
        raise ValueError(f"planar_to_chunky supports <= 8 planes, got {num_planes}")
    row_bytes = ((width + 15) // 16) * 2
    out = bytearray(width * height)
    full_bytes = width // 8
    rem_bits = width & 7

    for plane_idx in range(num_planes):
        plane = planes[plane_idx]
        bit_val = 1 << plane_idx
        for y in range(height):
            p_off = y * row_bytes
            o_off = y * width
            for xb in range(full_bytes):
                b = plane[p_off + xb]
                if b:
                    base = o_off + (xb << 3)
                    if b & 0x80:
                        out[base] |= bit_val
                    if b & 0x40:
                        out[base + 1] |= bit_val
                    if b & 0x20:
                        out[base + 2] |= bit_val
                    if b & 0x10:
                        out[base + 3] |= bit_val
                    if b & 0x08:
                        out[base + 4] |= bit_val
                    if b & 0x04:
                        out[base + 5] |= bit_val
                    if b & 0x02:
                        out[base + 6] |= bit_val
                    if b & 0x01:
                        out[base + 7] |= bit_val
            if rem_bits:
                b = plane[p_off + full_bytes]
                if b:
                    base = o_off + (full_bytes << 3)
                    for bit in range(rem_bits):
                        if b & (0x80 >> bit):
                            out[base + bit] |= bit_val
    return out


# ---------------------------------------------------------------------------
# Delta Codec 1: Method 5 (Byte Vertical Delta with Column Skips)
# ---------------------------------------------------------------------------

def decode_dlta_method5(
    dlta_data: bytes | memoryview,
    plane_buffers: list[bytearray],
    row_bytes: int,
    height: int,
) -> None:
    """Apply an ANIM-5 DLTA chunk in-place to plane_buffers."""
    if len(dlta_data) < 64:
        return
    pointers = struct.unpack_from(">16I", dlta_data, 0)
    n = len(dlta_data)

    for plane_idx in range(min(len(plane_buffers), 8)):
        plane_off = pointers[plane_idx]
        if plane_off == 0 or plane_off >= n:
            continue
        plane = plane_buffers[plane_idx]
        plen = len(plane)
        src = plane_off

        for col in range(row_bytes):
            if src >= n:
                break
            op_count = dlta_data[src]
            src += 1
            if op_count == 0:
                continue

            row = 0
            for _ in range(op_count):
                if src >= n:
                    break
                op = dlta_data[src]
                src += 1

                if op == 0:
                    if src + 1 >= n:
                        break
                    count = dlta_data[src]
                    value = dlta_data[src + 1]
                    src += 2
                    for _ in range(count):
                        dest = row * row_bytes + col
                        if dest < plen:
                            plane[dest] = value
                        row += 1
                elif op & 0x80:
                    count = op & 0x7F
                    for _ in range(count):
                        if src >= n:
                            break
                        dest = row * row_bytes + col
                        if dest < plen:
                            plane[dest] = dlta_data[src]
                        src += 1
                        row += 1
                else:
                    row += op


# ---------------------------------------------------------------------------
# Delta Codec 2: NewTek Proprietary ANIM-7 (all 6 ANHD.bits variants)
# ---------------------------------------------------------------------------

def decode_dlta_method7(
    dlta_data: bytes | memoryview,
    plane_buffers: list[bytearray],
    row_bytes: int,
    bits: int,
) -> None:
    """Apply a NewTek ANIM-7 DLTA chunk in-place.

    Unlike standard IFF ANIM-7 (which has a 64-byte pointer table), NewTek's
    Switcher streams planes sequentially with NO pointer table, ending each
    plane with a zero opcode.

    ANHD.bits selects the unit size and stride direction:
      - 0x00: Word Horizontal (2-byte unit, step = 2)
      - 0x01: Long Horizontal (4-byte unit, step = 4)
      - 0x10: Word Vertical   (2-byte unit, step = row_bytes)
      - 0x11: Long Vertical   (4-byte unit, step = row_bytes)
      - 0x40: Byte Horizontal (1-byte unit, step = 1)
      - 0x50: Byte Vertical   (1-byte unit, step = row_bytes)
    """
    n = len(dlta_data)
    src = 0

    if bits in (0x40, 0x50):  # Byte Horizontal / Byte Vertical
        step = 1 if bits == 0x40 else row_bytes
        for plane in plane_buffers:
            pos = 0
            plen = len(plane)
            while src < n:
                (op,) = struct.unpack_from(">b", dlta_data, src)
                src += 1
                if op == 0:
                    break
                if src + 2 > n:
                    return
                (skip,) = struct.unpack_from(">h", dlta_data, src)
                src += 2
                pos += skip
                if op > 0:
                    for _ in range(op):
                        if src >= n:
                            return
                        if 0 <= pos < plen:
                            plane[pos] = dlta_data[src]
                        src += 1
                        pos += step
                elif op == -1:
                    # Pure skip opcode — no fill byte follows.
                    continue
                else:
                    if src >= n:
                        return
                    val = dlta_data[src]
                    src += 1
                    for _ in range(-op):
                        if 0 <= pos < plen:
                            plane[pos] = val
                        pos += step

    elif bits in (0x00, 0x10):  # Word Horizontal / Word Vertical
        step = 2 if bits == 0x00 else row_bytes
        for plane in plane_buffers:
            pos = 0
            plen = len(plane)
            while src + 2 <= n:
                (op,) = struct.unpack_from(">h", dlta_data, src)
                src += 2
                if op == 0:
                    break
                if src + 2 > n:
                    return
                (skip,) = struct.unpack_from(">h", dlta_data, src)
                src += 2
                pos += skip * 2
                if op > 0:
                    for _ in range(op):
                        if src + 2 > n:
                            return
                        if 0 <= pos and pos + 2 <= plen:
                            plane[pos : pos + 2] = dlta_data[src : src + 2]
                        src += 2
                        pos += step
                elif op == -1:
                    continue
                else:
                    if src + 2 > n:
                        return
                    word = dlta_data[src : src + 2]
                    src += 2
                    for _ in range((-op) & 0xFFFF):
                        if 0 <= pos and pos + 2 <= plen:
                            plane[pos : pos + 2] = word
                        pos += step

    elif bits in (0x01, 0x11):  # Long Horizontal / Long Vertical
        step = 4 if bits == 0x01 else row_bytes
        for plane in plane_buffers:
            pos = 0
            plen = len(plane)
            while src + 2 <= n:
                (op,) = struct.unpack_from(">h", dlta_data, src)
                src += 2
                if op == 0:
                    break
                if src + 2 > n:
                    return
                (skip,) = struct.unpack_from(">h", dlta_data, src)
                src += 2
                pos += skip * 4
                if op > 0:
                    for _ in range(op):
                        if src + 4 > n:
                            return
                        if 0 <= pos and pos + 4 <= plen:
                            plane[pos : pos + 4] = dlta_data[src : src + 4]
                        src += 4
                        pos += step
                elif op == -1:
                    continue
                else:
                    if src + 4 > n:
                        return
                    lword = dlta_data[src : src + 4]
                    src += 4
                    for _ in range((-op) & 0xFFFF):
                        if 0 <= pos and pos + 4 <= plen:
                            plane[pos : pos + 4] = lword
                        pos += step


# ---------------------------------------------------------------------------
# Delta Codec 3: NewTek Proprietary ANIM-8 (Reverse-Order Bulk MOVEM.L Copy)
# ---------------------------------------------------------------------------

def decode_dlta_method8(dlta_data: bytes | memoryview, plane_buffers: list[bytearray]) -> None:
    """Apply a NewTek ANIM-8 DLTA chunk in-place.

    Header: 12 bytes per bitplane:
      - word_offset (uint32 BE): start offset in 16-bit words
      - word_count  (uint32 BE): total words overwritten
      - packed      (uint32 BE): high 16 bits = count of 52-byte MOVEM.L blocks;
                                 low  16 bits = remaining word count
    Payload follows the 12*depth header in reverse destination order:
      1. Optional 1 word (2 bytes) if low & 1
      2. (low & ~1) // 2 longs (4 bytes each)
      3. high blocks of 52 bytes (13 longs each)
    """
    depth = len(plane_buffers)
    hdr_size = 12 * depth
    n = len(dlta_data)
    if n < hdr_size:
        return

    src = hdr_size
    for plane_idx in range(depth):
        word_off, word_cnt, packed = struct.unpack_from(">III", dlta_data, plane_idx * 12)
        if word_cnt == 0:
            continue
        plane = plane_buffers[plane_idx]
        plen = len(plane)
        dst_end = (word_off + word_cnt) * 2
        low = packed & 0xFFFF
        high = (packed >> 16) & 0xFFFF

        if low & 1:
            dst_end -= 2
            if src + 2 > n:
                return
            if 0 <= dst_end and dst_end + 2 <= plen:
                plane[dst_end : dst_end + 2] = dlta_data[src : src + 2]
            src += 2

        n_longs = (low & ~1) >> 1
        for _ in range(n_longs):
            dst_end -= 4
            if src + 4 > n:
                return
            if 0 <= dst_end and dst_end + 4 <= plen:
                plane[dst_end : dst_end + 4] = dlta_data[src : src + 4]
            src += 4

        for _ in range(high):
            dst_end -= 52
            if src + 52 > n:
                return
            if 0 <= dst_end and dst_end + 52 <= plen:
                plane[dst_end : dst_end + 52] = dlta_data[src : src + 52]
            src += 52


# ---------------------------------------------------------------------------
# Hardware DVE Extraction (768x241x3 + Sprite 1 0x152D0683)
# ---------------------------------------------------------------------------

def is_hardware_dve(width: int, height: int, num_planes: int, planes: list[bytearray]) -> bool:
    """Detect 3-bitplane Video Toaster Hardware DVE warp maps."""
    if width != 768 or height != 241 or num_planes != 3 or len(planes) < 3:
        return False
    p2 = planes[2]
    return len(p2) >= 4 + 4 * 241 and bytes(p2[:4]) == SPRITE1_CTRL_241


def extract_dve_frame(planes: list[bytearray], row_bytes: int) -> tuple[bytes, bytes]:
    """Decode (x_code[240*180], y_map[240]) from 3 Hardware DVE bitplanes."""
    p0, p1, p2 = planes[0], planes[1], planes[2]

    # Plane 2: 4-byte Sprite 1 header followed by 241 4-byte big-endian pairs
    # (wa, wb). Active rows r = 1..240 store srcY in top nibbles ((wb>>12)<<4)|(wa>>12).
    y_map = bytearray(DVE_GRID_HEIGHT)
    for row in range(DVE_GRID_HEIGHT):
        r = row + 1
        wa, wb = struct.unpack_from(">HH", p2, 4 + 4 * r)
        y_map[row] = ((wb >> 12) << 4) | (wa >> 12)

    # Plane 0 + Plane 1: two 4-pixel cells per byte (high nibble = even cell,
    # low nibble = odd cell). Combine into x_code = (n1 << 4) | n0 for cells 3..182.
    x_code = bytearray(DVE_GRID_WIDTH * DVE_GRID_HEIGHT)
    for row in range(DVE_GRID_HEIGHT):
        row_off = (row + 1) * row_bytes
        dst_base = row * DVE_GRID_WIDTH
        for c in range(DVE_GRID_WIDTH):
            cell = c + DVE_CELL_OFFSET
            b_idx = row_off + (cell >> 1)
            if (cell & 1) == 0:
                n0 = p0[b_idx] >> 4
                n1 = p1[b_idx] >> 4
            else:
                n0 = p0[b_idx] & 0x0F
                n1 = p1[b_idx] & 0x0F
            x_code[dst_base + c] = (n1 << 4) | n0

    return bytes(x_code), bytes(y_map)


# ---------------------------------------------------------------------------
# Helpers for Mode Detection
# ---------------------------------------------------------------------------

def _dominant_value(frame: bytes | bytearray) -> int:
    counts = [0] * 256
    for v in frame:
        counts[v] += 1
    best_v = 0
    best_c = counts[0]
    for v in range(1, 256):
        if counts[v] > best_c:
            best_c = counts[v]
            best_v = v
    return best_v


def _cmap_has_distinct_colors(cmap: list[tuple[int, int, int]], lo: int, hi: int) -> bool:
    if not cmap or lo >= len(cmap):
        return False
    hi = min(hi, len(cmap) - 1)
    if hi < lo:
        return False
    r0, g0, b0 = cmap[lo]
    min_r = max_r = r0
    min_g = max_g = g0
    min_b = max_b = b0
    for i in range(lo + 1, hi + 1):
        r, g, b = cmap[i]
        if r < min_r:
            min_r = r
        if r > max_r:
            max_r = r
        if g < min_g:
            min_g = g
        if g > max_g:
            max_g = g
        if b < min_b:
            min_b = b
        if b > max_b:
            max_b = b
    return (max_r - min_r) > 32 or (max_g - min_g) > 32 or (max_b - min_b) > 32


def _cmap_entry_dark(cmap: list[tuple[int, int, int]], idx: int) -> bool:
    if idx < 0 or idx >= len(cmap):
        return True
    r, g, b = cmap[idx]
    return r < 32 and g < 32 and b < 32


def _clamp(v: int, lo: int, hi: int) -> int:
    return lo if v < lo else (hi if v > hi else v)


# ---------------------------------------------------------------------------
# ToasterAnim: High-Level Canonical Decoder & Compositor
# ---------------------------------------------------------------------------

class ToasterAnim:
    """Canonical pure-Python decoder for NewTek Video Toaster ANIM/ILBM files."""

    def __init__(self, data: bytes | bytearray, name: str = "", sweep_steps: int = 30) -> None:
        self.name = name
        self._sweep_steps = sweep_steps

        self.width: int = 0
        self.height: int = 0
        self.num_planes: int = 0
        self.num_buffers: int = 2
        self.total_jiffies: int = 0
        self.cmap: list[tuple[int, int, int]] = []
        self.ops_seen: set[tuple[int, int]] = set()
        self.crud_tags: CrUDTags = parse_crud_tags(data)

        self.render_mode: RenderMode = RenderMode.MATTE
        self.dve_mode: DVEMode | None = None
        self._dve_glitch_roll: bool = False
        self._dve_frames: list[tuple[bytes, bytes]] = []
        self._frames: list[bytearray] = []
        self._gradient_map: bytearray | None = None

        self._max_val: int = 1
        self._effective_max_val: int = 1
        self._bg_value: int | None = None
        self._reveal_value: int | None = None
        self._swap_frame: int = 0
        self._color_swap_hard_cut: bool = False
        self._luma_style: str = "white_soft"  # white_soft | cmap_soft | cmap_opaque

        self._parse(memoryview(data))

    @classmethod
    def from_file(cls, path: str | Path, sweep_steps: int = 30) -> ToasterAnim:
        p = Path(path)
        return cls(p.read_bytes(), name=p.name, sweep_steps=sweep_steps)

    @classmethod
    def from_bytes(cls, data: bytes | bytearray, name: str = "", sweep_steps: int = 30) -> ToasterAnim:
        return cls(data, name=name, sweep_steps=sweep_steps)

    # --- Parsing ---

    def _parse(self, data: memoryview) -> None:
        chunk_id, chunk_size, offset = read_chunk_header(data, 0)
        if chunk_id != b"FORM" or offset + 4 > len(data):
            raise ValueError(f"Not a valid IFF FORM file: {self.name}")
        form_type = bytes(data[offset : offset + 4])
        offset += 4
        if form_type == b"ANIM":
            self._parse_anim(data, offset, chunk_size - 4)
        elif form_type == b"ILBM":
            self._parse_single_ilbm(data, offset, chunk_size - 4)
        else:
            raise ValueError(f"Unsupported IFF form type {form_type!r} in {self.name}")

    def _parse_ilbm_subform(self, data: memoryview, start: int, size: int) -> dict:
        offset = start
        end = min(len(data), start + size)
        fr: dict = {"bmhd": None, "anhd": None, "cmap": None, "body": None, "is_dlta": False}
        while offset + 8 <= end:
            cid, csz, doff = read_chunk_header(data, offset)
            if cid is None:
                break
            if cid == b"BMHD":
                fr["bmhd"] = parse_bmhd(data, doff, csz)
            elif cid == b"ANHD":
                fr["anhd"] = parse_anhd(data, doff, csz)
            elif cid == b"CMAP" and doff + csz <= len(data):
                fr["cmap"] = parse_cmap(data[doff : doff + csz])
            elif cid == b"BODY" and doff + csz <= len(data):
                fr["body"] = data[doff : doff + csz]
                fr["is_dlta"] = False
            elif cid == b"DLTA" and doff + csz <= len(data):
                fr["body"] = data[doff : doff + csz]
                fr["is_dlta"] = True
            offset = word_align(doff + csz)
        return fr

    def _parse_anim(self, data: memoryview, start: int, size: int) -> None:
        offset = start
        end = min(len(data), start + size)
        raw_frames: list[dict] = []

        while offset + 8 <= end:
            cid, csz, doff = read_chunk_header(data, offset)
            if cid is None:
                break
            if cid == b"FORM" and doff + 4 <= len(data) and bytes(data[doff : doff + 4]) == b"ILBM":
                raw_frames.append(self._parse_ilbm_subform(data, doff + 4, csz - 4))
            offset = word_align(doff + csz)

        # Ring buffer depth comes from frame 1's ANHD.interleave (0 defaults to 2).
        num_buffers = 2
        if len(raw_frames) > 1 and raw_frames[1]["anhd"] is not None:
            il = raw_frames[1]["anhd"].interleave
            if il > 0:
                num_buffers = il
        self.num_buffers = num_buffers
        plane_buffers: list[list[bytearray] | None] = [None] * num_buffers

        row_bytes = 0
        for frame_index, fr in enumerate(raw_frames):
            anhd: ANHD | None = fr["anhd"]
            bmhd: BMHD | None = fr["bmhd"]
            if anhd is not None and self.total_jiffies == 0 and anhd.abstime > 0:
                self.total_jiffies = anhd.abstime
            if fr["cmap"] is not None and not self.cmap:
                self.cmap = fr["cmap"]
            if bmhd is not None:
                self.width = bmhd.width
                self.height = bmhd.height
                self.num_planes = bmhd.num_planes
                row_bytes = bmhd.row_bytes
                self._max_val = (1 << self.num_planes) - 1
                self._effective_max_val = self._max_val

            body = fr["body"]
            if body is None:
                continue

            slot = frame_index % num_buffers
            if not fr["is_dlta"]:
                if bmhd is None:
                    raise ValueError(f"BODY without BMHD in {self.name}")
                planes = decode_body(body, bmhd)
                plane_buffers[slot] = planes
                if frame_index == 0 and is_hardware_dve(self.width, self.height, self.num_planes, planes):
                    self.render_mode = RenderMode.DVE
                if self.render_mode == RenderMode.DVE:
                    self._dve_frames.append(extract_dve_frame(planes, row_bytes))
                else:
                    self._frames.append(planar_to_chunky(planes, self.width, self.height, self.num_planes))
                continue

            if anhd is None or anhd.operation not in (5, 7, 8):
                continue
            self.ops_seen.add((anhd.operation, anhd.bits))

            # Frames 1..num_buffers-1 copy the immediately preceding buffer
            # before applying DLTA (NewTek MakeFromPrev flag in animatedeffects.a).
            if 0 < frame_index < num_buffers and plane_buffers[frame_index - 1] is not None:
                prev = plane_buffers[frame_index - 1]
                assert prev is not None
                plane_buffers[slot] = [bytearray(p) for p in prev]
            elif plane_buffers[slot] is None:
                plane_size = row_bytes * self.height
                plane_buffers[slot] = [bytearray(plane_size) for _ in range(self.num_planes)]

            buf = plane_buffers[slot]
            assert buf is not None
            if anhd.operation == 5:
                decode_dlta_method5(body, buf, row_bytes, self.height)
            elif anhd.operation == 7:
                decode_dlta_method7(body, buf, row_bytes, anhd.bits)
            elif anhd.operation == 8:
                decode_dlta_method8(body, buf)

            if self.render_mode == RenderMode.DVE:
                self._dve_frames.append(extract_dve_frame(buf, row_bytes))
            else:
                self._frames.append(planar_to_chunky(buf, self.width, self.height, self.num_planes))

        if self.render_mode == RenderMode.DVE:
            self._finalize_dve()
        elif len(self._frames) == 1 and self.num_planes > 1:
            self.render_mode = RenderMode.GRADIENT
            self._gradient_map = self._frames[0]
            self._generate_sweep_frames()
        elif self.num_planes > 1 and self._frames:
            self._detect_render_mode()

    def _parse_single_ilbm(self, data: memoryview, start: int, size: int) -> None:
        fr = self._parse_ilbm_subform(data, start, size)
        bmhd: BMHD | None = fr["bmhd"]
        body = fr["body"]
        if bmhd is None or body is None:
            raise ValueError(f"ILBM missing BMHD or BODY: {self.name}")
        if fr["cmap"] is not None:
            self.cmap = fr["cmap"]
        self.width = bmhd.width
        self.height = bmhd.height
        self.num_planes = bmhd.num_planes
        self._max_val = (1 << self.num_planes) - 1
        self._effective_max_val = self._max_val

        planes = decode_body(body, bmhd)
        chunky = planar_to_chunky(planes, self.width, self.height, self.num_planes)
        if self.num_planes > 1:
            self.render_mode = RenderMode.GRADIENT
            self._gradient_map = chunky
            self._generate_sweep_frames()
        else:
            self._frames = [chunky]
            self.render_mode = RenderMode.MATTE

    def _generate_sweep_frames(self) -> None:
        assert self._gradient_map is not None
        grad = self._gradient_map
        steps = self._sweep_steps
        min_v = min(grad) if grad else 0
        max_v = max(grad) if grad else 0
        max_val = self._max_val
        self._frames = []

        for i in range(steps):
            if steps <= 1 or i == steps - 1:
                self._frames.append(bytearray([max_val]) * len(grad))
            elif i == 0:
                self._frames.append(bytearray(len(grad)))
            else:
                t = i / (steps - 1)
                thresh = min_v + t * (max_v - min_v)
                self._frames.append(bytearray(max_val if v <= thresh else 0 for v in grad))

    # --- Mode Detection ---

    def _finalize_dve(self) -> None:
        if not self._dve_frames:
            return
        xc0 = self._dve_frames[0][0]
        xcl = self._dve_frames[-1][0]
        c0 = sum(1 for v in xc0 if v >= 64) / len(xc0)
        cl = sum(1 for v in xcl if v >= 64) / len(xcl)
        if c0 < 0.5 and cl >= 0.5:
            self.dve_mode = DVEMode.IN
        elif c0 >= 0.5 and cl < 0.5:
            self.dve_mode = DVEMode.OUT
        else:
            self.dve_mode = DVEMode.GLITCH
            self._swap_frame = len(self._dve_frames) // 2
            for _, ym in self._dve_frames:
                for r in range(DVE_GRID_HEIGHT):
                    if abs(ym[r] - r) > 16:
                        self._dve_glitch_roll = True
                        return

    def _detect_render_mode(self) -> None:
        if self._detect_color_alpha_4plus4():
            return
        if self._detect_aga_color_overlay():
            return
        if self._detect_low_plane_special():
            return
        self._detect_shape_or_matte()

    def _detect_color_alpha_4plus4(self) -> bool:
        """8-bitplane 4+4 color+alpha: 16 identical 16-entry CMAP blocks."""
        if self.num_planes != 8 or len(self.cmap) < 256 or len(self._frames) < 2:
            return False
        for block in range(16):
            base = self.cmap[block * 16]
            for k in range(1, 16):
                if self.cmap[block * 16 + k] != base:
                    return False
        self.render_mode = RenderMode.COLOR_ALPHA_4PLUS4
        best_idx = len(self._frames) // 2
        best_sum = -1
        for idx, frame in enumerate(self._frames):
            s = sum(v & 0x0F for v in frame)
            if s > best_sum:
                best_sum = s
                best_idx = idx
        self._swap_frame = best_idx
        return True

    def _detect_aga_color_overlay(self) -> bool:
        """5-8 bitplane Toaster 4000 full-color palette overlay transitions."""
        if self.num_planes < 5 or len(self.cmap) < (1 << self.num_planes) or len(self._frames) < 2:
            return False
        bg0 = _dominant_value(self._frames[0])
        bgl = _dominant_value(self._frames[-1])
        self.render_mode = RenderMode.COLOR_OVERLAY
        self._bg_value = bg0
        if bgl != bg0:
            self._reveal_value = bgl
            return True
        total = self.width * self.height
        best_idx = len(self._frames) // 2
        best_cov = -1
        for idx, frame in enumerate(self._frames):
            non_bg = sum(1 for v in frame if v != bg0)
            if non_bg > best_cov:
                best_cov = non_bg
                best_idx = idx
        self._swap_frame = best_idx
        self._color_swap_hard_cut = total > 0 and best_cov * 10 >= total * 9
        return True

    def _detect_low_plane_special(self) -> bool:
        """3-4 plane keyed glass/CMAP wipes, flash-flares, and graphic overlays."""
        if self.num_planes not in (3, 4) or len(self._frames) < 2:
            return False
        bg0 = _dominant_value(self._frames[0])
        bgl = _dominant_value(self._frames[-1])

        if bg0 == 0 and bgl == 1:
            self._bg_value = 0
            self._reveal_value = 1
            if self.num_planes == 4 and _cmap_has_distinct_colors(self.cmap, 2, self._max_val):
                self.render_mode = RenderMode.KEYED_CMAP
            else:
                self.render_mode = RenderMode.KEYED_GLASS
            return True

        if bg0 == 0 and bgl == 0 and self._max_val > 0:
            total = self.width * self.height
            if total == 0:
                return False
            best_idx = len(self._frames) // 2
            best_sum = 0
            for idx, frame in enumerate(self._frames):
                s = sum(frame)
                if s > best_sum:
                    best_sum = s
                    best_idx = idx
            if best_sum == 0:
                return False
            peak_mean = best_sum / (total * self._max_val)
            if peak_mean >= 0.50:
                self.render_mode = RenderMode.FLASH_FLARE
                self._swap_frame = best_idx
                return True
            self.render_mode = RenderMode.LUMA_OVERLAY
            self._bg_value = 0
            if _cmap_has_distinct_colors(self.cmap, 1, self._max_val):
                self._luma_style = "cmap_opaque" if _cmap_entry_dark(self.cmap, 0) else "cmap_soft"
            else:
                self._luma_style = "white_soft"
            return True

        return False

    def _detect_shape_or_matte(self) -> None:
        frame0 = self._frames[0]
        last_frame = self._frames[-1]
        mid_frame = self._frames[len(self._frames) // 2]
        all_values = set(frame0) | set(mid_frame) | set(last_frame)

        if len(all_values) <= 4:
            bg = _dominant_value(frame0)
            self._bg_value = bg
            other_vals = [v for v in sorted(all_values) if v != bg]
            if other_vals:
                last_counts: dict[int, int] = {}
                for v in last_frame:
                    last_counts[v] = last_counts.get(v, 0) + 1
                reveal = max(other_vals, key=lambda v: last_counts.get(v, 0))
                silhouette = min(other_vals, key=lambda v: last_counts.get(v, 0))
                if last_counts.get(reveal, 0) < (self.width * self.height) // 3:
                    if self.num_planes == 2:
                        self.render_mode = RenderMode.DROPOUTS if self.crud_tags.has_latch else RenderMode.LUMA_OVERLAY
                        self._luma_style = "white_soft"
                    else:
                        self.render_mode = RenderMode.MATTE
                    return
                if reveal != silhouette:
                    self._reveal_value = reveal
                    self.render_mode = RenderMode.SILHOUETTE
                    return
            # Simple 2-value bg/fg wipe (no silhouette).
            self.render_mode = RenderMode.MATTE
            return

        # Standard multi-plane soft matte: normalize to actual peak value observed.
        self.render_mode = RenderMode.MATTE
        max_seen = max((max(f) for f in self._frames if f), default=0)
        if 0 < max_seen < self._max_val:
            self._effective_max_val = max_seen

    # --- Public Properties & Frame Decoding ---

    @property
    def num_frames(self) -> int:
        return len(self._dve_frames) if self.render_mode == RenderMode.DVE else len(self._frames)

    @property
    def is_interlaced(self) -> bool:
        return self.crud_tags.is_interlaced or self.height >= 480

    @property
    def fields_per_frame(self) -> int:
        """Resolved 60Hz NTSC field hold count per animation frame."""
        if self.render_mode == RenderMode.GRADIENT:
            return 2
        base = self.total_jiffies if self.total_jiffies > 0 else self.num_frames
        if base <= 0:
            return 1
        fpf = 1
        if self.crud_tags.med_fcount > 2:
            fpf = self.crud_tags.med_fcount
        elif self.crud_tags.fast_fcount > 1:
            fpf = self.crud_tags.fast_fcount
        if self.is_interlaced and fpf < 2:
            fpf = 2
        if fpf == 1 and base < 60:
            fpf = self.crud_tags.med_fcount if self.crud_tags.med_fcount >= 2 else 2
        return fpf

    @property
    def duration_seconds(self) -> float:
        """Native playback duration in seconds (60Hz NTSC fields / 60)."""
        if self.render_mode == RenderMode.GRADIENT:
            steps = self.num_frames if self.num_frames > 0 else self._sweep_steps
            return (steps * 2) / 60.0
        base = self.total_jiffies if self.total_jiffies > 0 else self.num_frames
        return (base * self.fields_per_frame) / 60.0

    @property
    def is_looping(self) -> bool:
        return self.crud_tags.is_looping

    @property
    def has_dve(self) -> bool:
        return self.render_mode == RenderMode.DVE

    @property
    def mode_summary(self) -> str:
        if self.render_mode == RenderMode.GRADIENT:
            codec = "ILBM gradient"
        else:
            ops = sorted({op for op, _ in self.ops_seen})
            codec = "ANIM op" + "/".join(str(o) for o in ops) if ops else "ANIM"
            if self.num_buffers != 2:
                codec += f" {self.num_buffers}buf"
        kind = f"DVE {self.dve_mode.value}" if self.dve_mode else self.render_mode.value
        return f"{codec} | {self.width}x{self.height}x{self.num_planes} | {kind}"

    def raw_frame(self, index: int) -> bytes:
        if index < 0 or index >= self.num_frames:
            raise IndexError(f"Frame {index} out of range (0..{self.num_frames - 1})")
        if self.render_mode == RenderMode.DVE:
            return self._dve_frames[index][0]
        return bytes(self._frames[index])

    def frame(self, index: int) -> DecodedFrame:
        n = self.num_frames
        if index < 0 or index >= n:
            raise IndexError(f"Frame {index} out of range (0..{n - 1})")

        if self.render_mode == RenderMode.DVE:
            x_code, y_map = self._dve_frames[index]
            assert self.dve_mode is not None
            use_xfade = self.dve_mode == DVEMode.GLITCH and not self._dve_glitch_roll
            xfade = (255 * index // (n - 1)) if (use_xfade and n > 1) else (255 if use_xfade else 0)
            return DecodedFrame(
                width=DVE_GRID_WIDTH,
                height=DVE_GRID_HEIGHT,
                dve=DVEFrame(
                    width=DVE_GRID_WIDTH,
                    height=DVE_GRID_HEIGHT,
                    x_code=x_code,
                    y_map=y_map,
                    mode=self.dve_mode,
                    swap_to=(self.dve_mode == DVEMode.GLITCH and self._dve_glitch_roll and index >= self._swap_frame),
                    use_crossfade=use_xfade,
                    crossfade=xfade,
                ),
            )

        raw = self._frames[index]
        size = self.width * self.height
        alpha = bytearray(size)
        mode = self.render_mode

        if mode == RenderMode.COLOR_ALPHA_4PLUS4:
            bg_a = 255 if index >= self._swap_frame else 0
            alpha[:] = bytes([bg_a]) * size
            ov = bytearray(size * 4)
            cmap = self.cmap
            for idx, v in enumerate(raw):
                oa = (v & 0x0F) * 17
                if oa and v < len(cmap):
                    r, g, b = cmap[v]
                    p = idx * 4
                    ov[p] = r
                    ov[p + 1] = g
                    ov[p + 2] = b
                    ov[p + 3] = oa
            return DecodedFrame(self.width, self.height, alpha=alpha, overlay_rgba=ov)

        if mode == RenderMode.FLASH_FLARE:
            bg_a = 255 if index >= self._swap_frame else 0
            alpha[:] = bytes([bg_a]) * size
            ov = bytearray(size * 4)
            denom = max(self._max_val, 1)
            half = denom // 2
            for idx, v in enumerate(raw):
                if v:
                    p = idx * 4
                    ov[p] = 255
                    ov[p + 1] = 255
                    ov[p + 2] = 255
                    ov[p + 3] = (v * 255 + half) // denom
            return DecodedFrame(self.width, self.height, alpha=alpha, overlay_rgba=ov)

        if mode in (RenderMode.KEYED_GLASS, RenderMode.KEYED_CMAP):
            bg_val = 0 if self._bg_value is None else self._bg_value
            rev_val = 1 if self._reveal_value is None else self._reveal_value
            ov = bytearray(size * 4)
            cmap = self.cmap
            denom = max(self._max_val - 1, 1)
            for idx, v in enumerate(raw):
                if v == bg_val:
                    alpha[idx] = 0
                elif v == rev_val:
                    alpha[idx] = 255
                else:
                    alpha[idx] = 128
                    p = idx * 4
                    if mode == RenderMode.KEYED_CMAP and v < len(cmap):
                        r, g, b = cmap[v]
                        ov[p] = r
                        ov[p + 1] = g
                        ov[p + 2] = b
                        ov[p + 3] = 255
                    else:
                        ov[p] = 255
                        ov[p + 1] = 255
                        ov[p + 2] = 255
                        ov[p + 3] = ((v - 1) * 220) // denom
            return DecodedFrame(self.width, self.height, alpha=alpha, overlay_rgba=ov)

        if mode in (RenderMode.LUMA_OVERLAY, RenderMode.DROPOUTS):
            bg_a = (255 * index // (n - 1)) if n > 1 else 255
            alpha[:] = bytes([bg_a]) * size
            ov = bytearray(size * 4)
            bg_val = 0 if self._bg_value is None else self._bg_value
            denom = max(self._max_val, 1)
            half = denom // 2
            cmap = self.cmap
            for idx, v in enumerate(raw):
                if v == bg_val:
                    continue
                p = idx * 4
                if mode == RenderMode.DROPOUTS:
                    # v=1 crisp white VHS streaks, v=2 black speckles, v=3 x=0 latch (skip).
                    if v == 1:
                        ov[p] = 255
                        ov[p + 1] = 255
                        ov[p + 2] = 255
                        ov[p + 3] = 255
                    elif v == 2:
                        ov[p + 3] = 255
                elif self._luma_style == "cmap_opaque" and v < len(cmap):
                    r, g, b = cmap[v]
                    ov[p] = r
                    ov[p + 1] = g
                    ov[p + 2] = b
                    ov[p + 3] = 255
                elif self._luma_style == "cmap_soft" and v < len(cmap):
                    r, g, b = cmap[v]
                    ov[p] = r
                    ov[p + 1] = g
                    ov[p + 2] = b
                    ov[p + 3] = (v * 255 + half) // denom
                else:
                    ov[p] = 255
                    ov[p + 1] = 255
                    ov[p + 2] = 255
                    ov[p + 3] = (v * 255 + half) // denom
            return DecodedFrame(self.width, self.height, alpha=alpha, overlay_rgba=ov)

        if mode == RenderMode.COLOR_OVERLAY:
            ov = bytearray(size * 4)
            cmap = self.cmap
            if self._reveal_value is None:
                if self._color_swap_hard_cut:
                    default_a = 255 if index >= self._swap_frame else 0
                elif n > 1:
                    default_a = 255 * index // (n - 1)
                else:
                    default_a = 255
            else:
                default_a = 0
            for idx, v in enumerate(raw):
                if self._reveal_value is not None and v == self._reveal_value:
                    alpha[idx] = 255
                elif self._bg_value is not None and v == self._bg_value:
                    alpha[idx] = default_a
                else:
                    alpha[idx] = default_a
                    if v < len(cmap):
                        r, g, b = cmap[v]
                        p = idx * 4
                        ov[p] = r
                        ov[p + 1] = g
                        ov[p + 2] = b
                        ov[p + 3] = 255
            return DecodedFrame(self.width, self.height, alpha=alpha, overlay_rgba=ov)

        if mode == RenderMode.SILHOUETTE:
            sil = bytearray(size)
            bg_val = self._bg_value
            rev_val = self._reveal_value
            for idx, v in enumerate(raw):
                if v == rev_val:
                    alpha[idx] = 255
                elif v != bg_val:
                    sil[idx] = 255
            return DecodedFrame(self.width, self.height, alpha=alpha, silhouette=sil)

        # MATTE or GRADIENT
        if self._bg_value is not None and mode == RenderMode.MATTE:
            bg_val = self._bg_value
            for idx, v in enumerate(raw):
                if v != bg_val:
                    alpha[idx] = 255
            return DecodedFrame(self.width, self.height, alpha=alpha)

        matte_max = max(self._effective_max_val, 1)
        half = matte_max // 2
        for idx, v in enumerate(raw):
            alpha[idx] = 255 if v >= matte_max else (v * 255 + half) // matte_max
        return DecodedFrame(self.width, self.height, alpha=alpha)

    # --- Pure-Python Software Compositor ---

    def blend_rgb(
        self,
        src_a: bytes | bytearray,
        src_b: bytes | bytearray,
        out_w: int,
        out_h: int,
        index: int,
    ) -> bytearray:
        """Composite two packed RGB24 images (out_w * out_h * 3 bytes) for frame index."""
        expected = out_w * out_h * 3
        if len(src_a) != expected or len(src_b) != expected:
            raise ValueError(f"Expected {expected} RGB24 bytes for {out_w}x{out_h}")

        fr = self.frame(index)
        if fr.dve is not None:
            return _blend_dve_rgb(src_a, src_b, out_w, out_h, fr.dve)

        assert fr.alpha is not None
        out = bytearray(expected)
        fw, fh = fr.width, fr.height
        x_map = [(x * fw) // out_w for x in range(out_w)]
        y_map = [(y * fh) // out_h for y in range(out_h)]

        alpha = fr.alpha
        sil = fr.silhouette
        ov = fr.overlay_rgba

        for y in range(out_h):
            ay_base = y_map[y] * fw
            row_rgb = y * out_w * 3
            for x in range(out_w):
                a_idx = ay_base + x_map[x]
                p = row_rgb + x * 3

                if sil is not None and sil[a_idx]:
                    continue  # Black silhouette (0, 0, 0)

                a = alpha[a_idx]
                inv = 255 - a
                r = (src_a[p] * inv + src_b[p] * a) // 255
                g = (src_a[p + 1] * inv + src_b[p + 1] * a) // 255
                b = (src_a[p + 2] * inv + src_b[p + 2] * a) // 255

                if ov is not None:
                    o_idx = a_idx * 4
                    oa = ov[o_idx + 3]
                    if oa == 255:
                        r, g, b = ov[o_idx], ov[o_idx + 1], ov[o_idx + 2]
                    elif oa:
                        oinv = 255 - oa
                        r = (r * oinv + ov[o_idx] * oa) // 255
                        g = (g * oinv + ov[o_idx + 1] * oa) // 255
                        b = (b * oinv + ov[o_idx + 2] * oa) // 255

                out[p] = r
                out[p + 1] = g
                out[p + 2] = b

        return out


def _blend_dve_rgb(
    src_a: bytes | bytearray,
    src_b: bytes | bytearray,
    out_w: int,
    out_h: int,
    dve: DVEFrame,
) -> bytearray:
    """Pure-Python RGB24 Hardware DVE warp compositor."""
    if dve.mode == DVEMode.OUT:
        bg, fg = src_b, src_a
    elif dve.mode == DVEMode.GLITCH:
        if dve.use_crossfade:
            if dve.crossfade == 0:
                bg = fg = src_a
            elif dve.crossfade == 255:
                bg = fg = src_b
            else:
                a = dve.crossfade
                inv = 255 - a
                blended = bytearray(len(src_a))
                for i in range(len(src_a)):
                    blended[i] = (src_a[i] * inv + src_b[i] * a) // 255
                bg = fg = blended
        elif dve.swap_to:
            bg = fg = src_b
        else:
            bg = fg = src_a
    else:
        bg, fg = src_a, src_b

    cell_map = [min((ox * DVE_GRID_WIDTH * 256) // out_w >> 8, DVE_GRID_WIDTH - 1) for ox in range(out_w)]
    frac_x_map = [((ox * DVE_GRID_WIDTH * 256) // out_w) & 255 for ox in range(out_w)]

    row_map: list[int] = []
    sy_map: list[int] = []
    ym = dve.y_map
    for oy in range(out_h):
        fy = (oy * DVE_GRID_HEIGHT * 256) // out_h
        row = min(fy >> 8, DVE_GRID_HEIGHT - 1)
        frac_y = fy & 255
        row_map.append(row)
        v0 = _clamp(ym[row], 0, DVE_GRID_HEIGHT - 1)
        v_fixed = v0 * 256 + frac_y
        if row + 1 < DVE_GRID_HEIGHT:
            v1 = _clamp(ym[row + 1], 0, DVE_GRID_HEIGHT - 1)
            if abs(v1 - v0) <= 4:
                v_fixed = v0 * 256 + (v1 - v0) * frac_y
        sy = (v_fixed * (out_h - 1) + (DVE_GRID_HEIGHT - 1) * 128) // ((DVE_GRID_HEIGHT - 1) * 256)
        sy_map.append(_clamp(sy, 0, out_h - 1))

    out = bytearray(out_w * out_h * 3)
    xc_buf = dve.x_code
    x_denom = DVE_GRID_WIDTH * 256
    x_half = x_denom // 2

    for oy in range(out_h):
        row = row_map[oy]
        x_row_base = row * DVE_GRID_WIDTH
        dst_row = oy * out_w * 3
        fg_row = sy_map[oy] * out_w * 3

        for ox in range(out_w):
            cell = cell_map[ox]
            xc = xc_buf[x_row_base + cell]
            dp = dst_row + ox * 3

            if xc >= 64:
                u0 = _clamp(DVE_X_ORIGIN - xc, 0, DVE_GRID_WIDTH)
                fx = frac_x_map[ox]
                u_fixed = u0 * 256 + fx
                if cell + 1 < DVE_GRID_WIDTH:
                    nxc = xc_buf[x_row_base + cell + 1]
                    if nxc >= 64:
                        u1 = _clamp(DVE_X_ORIGIN - nxc, 0, DVE_GRID_WIDTH)
                        if abs(u1 - u0) <= 8:
                            u_fixed = u0 * 256 + (u1 - u0) * fx
                sx = _clamp((u_fixed * (out_w - 1) + x_half) // x_denom, 0, out_w - 1)
                fp = fg_row + sx * 3
                out[dp] = fg[fp]
                out[dp + 1] = fg[fp + 1]
                out[dp + 2] = fg[fp + 2]
            elif 1 <= xc <= 7:
                keep = 10 - xc
                out[dp] = (bg[dp] * keep) // 10
                out[dp + 1] = (bg[dp + 1] * keep) // 10
                out[dp + 2] = (bg[dp + 2] * keep) // 10
            elif 16 <= xc <= 23:
                r, g, b = SMPTE_MATTE_COLORS[xc - 16]
                out[dp] = r
                out[dp + 1] = g
                out[dp + 2] = b
            else:
                out[dp] = bg[dp]
                out[dp + 1] = bg[dp + 1]
                out[dp + 2] = bg[dp + 2]

    return out


# ---------------------------------------------------------------------------
# Zero-Dependency PPM Writer & Test Pattern Helpers (for CLI inspection)
# ---------------------------------------------------------------------------

def write_ppm(path: str | Path, rgb: bytes | bytearray, width: int, height: int) -> None:
    """Write an RGB24 buffer to a binary Netpbm PPM (P6) file (stdlib only)."""
    header = f"P6\n{width} {height}\n255\n".encode("ascii")
    Path(path).write_bytes(header + bytes(rgb))


def make_test_pattern_rgb(width: int, height: int, variant: str = "A") -> bytearray:
    """Generate simple RGB24 test patterns (A = color bars, B = checkerboard)."""
    buf = bytearray(width * height * 3)
    if variant == "A":
        bars = [
            (205, 205, 205), (215, 215, 30), (30, 215, 215), (30, 195, 30),
            (215, 30, 215), (215, 30, 30), (30, 30, 215),
        ]
        for y in range(height):
            row = y * width * 3
            for x in range(width):
                r, g, b = bars[min((x * len(bars)) // width, len(bars) - 1)]
                p = row + x * 3
                buf[p], buf[p + 1], buf[p + 2] = r, g, b
    else:
        cell = max(4, width // 12)
        for y in range(height):
            row = y * width * 3
            for x in range(width):
                r, g, b = (25, 110, 195) if (((x // cell) + (y // cell)) & 1) else (15, 55, 110)
                if abs(x / width - y / height) < 0.07:
                    r, g, b = (215, 110, 35)
                p = row + x * 3
                buf[p], buf[p + 1], buf[p + 2] = r, g, b
    return buf


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Inspect and decode Amiga Video Toaster ANIM/ILBM files (pure Python).")
    parser.add_argument("file", help="Path to an ANIM or ILBM file")
    parser.add_argument("--ppm-dir", metavar="DIR", help="Optional directory to export blended RGB frames as PPM")
    args = parser.parse_args()

    anim = ToasterAnim.from_file(args.file)
    ops_fmt = ", ".join(
        f"op{op}({ANIM7_MODE_NAMES.get(bits, hex(bits)) if op == 7 else hex(bits)})"
        for op, bits in sorted(anim.ops_seen)
    ) or "BODY-only"
    print(f"File:        {anim.name}")
    print(f"Summary:     {anim.mode_summary}")
    print(f"Dimensions:  {anim.width}x{anim.height} ({anim.num_planes} bitplanes)")
    print(f"Frames:      {anim.num_frames} ({anim.duration_seconds:.2f}s, {anim.num_buffers}-buffer ring)")
    print(f"Delta ops:   {ops_fmt}")
    print(f"CrUD tags:   is_looping={anim.crud_tags.is_looping}, has_latch={anim.crud_tags.has_latch}")
    print(f"CMAP colors: {len(anim.cmap)}")

    if args.ppm_dir:
        out_dir = Path(args.ppm_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        w = 180 if anim.has_dve else anim.width
        h = 120 if anim.has_dve else anim.height
        img_a = make_test_pattern_rgb(w, h, "A")
        img_b = make_test_pattern_rgb(w, h, "B")
        for i in range(anim.num_frames):
            rgb = anim.blend_rgb(img_a, img_b, w, h, i)
            write_ppm(out_dir / f"frame_{i:04d}.ppm", rgb, w, h)
        print(f"Wrote {anim.num_frames} PPM frames ({w}x{h}) to {out_dir}")

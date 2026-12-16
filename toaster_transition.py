"""
Video Toaster Transition Engine

Parses NewTek Video Toaster effect files (IFF ANIM and IFF ILBM) and produces
transition alpha maps, silhouette masks, and color/alpha overlays suitable for
blending between two images in pygame/PIL.

Supports:
  - ANIM files with Method 5 (byte vertical delta) compression
  - ANIM files with Method 7 (NewTek proprietary ANIM-7: all 6 variants —
    0x00 WH, 0x01 LH, 0x10 WV, 0x11 LV, 0x40 BH, 0x50 BV)
  - ANIM files with Method 8 (NewTek reverse-order bulk block copy)
  - ANIM files with Method 0 (standard ILBM BODY) frames
  - Arbitrary N-buffer ANHD interleave (2, 4, 6, 8, 10) with MakeFromPrev
  - 2-bitplane silhouette wipes (e.g., Kiki wipes, aerobics, bear, arrow)
  - 8-bitplane 4+4 color+alpha overlays (e.g., kikibell)
  - 5-8 bitplane AGA palette color overlays (e.g., gears up color !, baseball !)
  - Static ILBM dissolve gradient maps (normalized to min..max pixel range)
  - ByteRun1 compressed BODY chunks (with optional masking plane)

Usage:
    from toaster_transition import ToasterTransition

    tx = ToasterTransition("effects/kiki wave")
    # tx.num_frames tells you how many frames the transition has
    # tx.get_frame_layers(frame_index) returns (alpha, silhouette, overlay_rgba)
"""

import struct
from pathlib import Path

import numpy as np

try:
    from PIL import Image
except ImportError:
    Image = None


# ---------------------------------------------------------------------------
# Hardware DVE warp decoding (768x241x3 with Amiga Sprite 1 header 0x152D0683)
# ---------------------------------------------------------------------------

_DVE_GRID_W = 180
_DVE_GRID_H = 240
_DVE_CELL_OFFSET = 3
_DVE_X_ORIGIN = 250

# Standard SMPTE EG 1-1990 75% color bars + black matte for xCode 16..23
_SMPTE_MATTE_COLORS = np.array(
    [
        [0, 0, 191],      # 16: 75% Blue
        [191, 0, 0],      # 17: 75% Red
        [191, 0, 191],    # 18: 75% Magenta
        [0, 191, 0],      # 19: 75% Green
        [0, 191, 191],    # 20: 75% Cyan
        [191, 191, 0],    # 21: 75% Yellow
        [191, 191, 191],  # 22: 75% White / Grey
        [0, 0, 0],        # 23: Black matte
    ],
    dtype=np.uint8,
)


def _is_hardware_dve(width, height, num_planes, planes):
    if width != 768 or height != 241 or num_planes != 3 or len(planes) < 3:
        return False
    p2 = planes[2]
    return len(p2) >= 4 + 4 * 241 and bytes(p2[:4]) == b"\x15\x2d\x06\x83"


def _extract_dve_frame(planes, row_bytes):
    """Extract (x_code[240, 180], y_map[240]) from 3 Hardware DVE bitplanes."""
    p0 = np.frombuffer(planes[0], dtype=np.uint8).reshape(241, row_bytes)[1:, :96]
    p1 = np.frombuffer(planes[1], dtype=np.uint8).reshape(241, row_bytes)[1:, :96]
    n0 = np.empty((240, 192), dtype=np.uint8)
    n0[:, 0::2] = p0 >> 4
    n0[:, 1::2] = p0 & 0x0F
    n1 = np.empty((240, 192), dtype=np.uint8)
    n1[:, 0::2] = p1 >> 4
    n1[:, 1::2] = p1 & 0x0F
    x_code = ((n1 << 4) | n0)[:, _DVE_CELL_OFFSET : _DVE_CELL_OFFSET + _DVE_GRID_W].copy()

    p2_words = np.frombuffer(planes[2], dtype=">u2", offset=4, count=241 * 2).reshape(241, 2)[1:]
    y_map = (((p2_words[:, 1] >> 12) << 4) | (p2_words[:, 0] >> 12)).astype(np.uint8)
    return x_code, y_map


def _cmap_has_distinct_colors(cmap, lo, hi):
    if cmap is None or len(cmap) == 0 or lo >= len(cmap):
        return False
    hi = min(hi, len(cmap) - 1)
    if hi < lo:
        return False
    sub = cmap[lo : hi + 1].astype(np.int32)
    return bool((sub.max(axis=0) - sub.min(axis=0)).max() > 32)


def _cmap_entry_dark(cmap, idx):
    if cmap is None or idx < 0 or idx >= len(cmap):
        return True
    return bool((cmap[idx] < 32).all())


def _parse_crud_tags(data):
    """Parse trailing NewTek FORM CrUD TAGS chunk for loop, latch, interlace, and speed tags."""
    info = {
        "is_looping": False,
        "has_latch": False,
        "is_interlaced": False,
        "slow_fcount": 0,
        "med_fcount": 0,
        "fast_fcount": 0,
    }
    offset = 0
    n = len(data)
    while offset + 8 <= n:
        chunk_id, chunk_size, data_offset = _read_chunk_header(data, offset)
        if chunk_id is None:
            break
        if chunk_id == b"FORM" and data_offset + 4 <= n and data[data_offset : data_offset + 4] == b"CrUD":
            sub_off = data_offset + 4
            sub_end = min(n, data_offset + chunk_size)
            while sub_off + 8 <= sub_end:
                sc_id, sc_size, sc_data = _read_chunk_header(data, sub_off)
                if sc_id is None:
                    break
                if sc_id == b"TAGS":
                    t_end = min(sub_end, sc_data + sc_size)
                    t_off = sc_data
                    while t_off + 8 <= t_end:
                        tid, tval = struct.unpack(">II", data[t_off : t_off + 8])
                        if tid == 0:
                            break
                        if tid & 0x80000000:
                            tag_num = tid & 0xFFFF
                            if tag_num == 0x0011 and tval != 0:  # TagLoopAnims
                                info["is_looping"] = True
                            elif tag_num in (0x0038, 0x0039) and tval != 0:  # TagLatchAM/BM
                                info["has_latch"] = True
                            elif tag_num == 0x0041 and tval != 0:  # TagInterlaced
                                info["is_interlaced"] = True
                            elif tag_num == 0x0057:  # TagSlowFCount
                                info["slow_fcount"] = tval
                            elif tag_num == 0x0058:  # TagMedFCount
                                info["med_fcount"] = tval
                            elif tag_num == 0x0059:  # TagFastFCount
                                info["fast_fcount"] = tval
                            t_off += 8
                        else:
                            t_off += 8 + _word_align(tval)
                sub_off = _word_align(sc_data + sc_size)
        offset = _word_align(data_offset + chunk_size)
    return info


def is_looping_file(path):
    """Fast check for NewTek TagLoopAnims (0x80000011=1) without decoding bitplanes."""
    try:
        data = Path(path).read_bytes()
    except OSError:
        return False
    return _parse_crud_tags(data)["is_looping"]


# ---------------------------------------------------------------------------
# IFF chunk parsing
# ---------------------------------------------------------------------------

def _read_chunk_header(data, offset):
    """Read a 4-byte chunk ID and 4-byte big-endian size."""
    if offset + 8 > len(data):
        return None, 0, offset
    chunk_id = data[offset:offset + 4]
    chunk_size = struct.unpack(">I", data[offset + 4:offset + 8])[0]
    return chunk_id, chunk_size, offset + 8


def _word_align(offset):
    return (offset + 1) & ~1


# ---------------------------------------------------------------------------
# ByteRun1 decompression (standard Amiga ILBM BODY compression)
# ---------------------------------------------------------------------------

def _unpack_byterun1_streaming(data, offset, unpacked_size):
    """Decompress ByteRun1 from a specific offset, return (bytes, new_offset)."""
    out = bytearray()
    i = offset
    n = len(data)
    while len(out) < unpacked_size and i < n:
        b = data[i]
        i += 1
        if b <= 127:
            count = b + 1
            out.extend(data[i:i + count])
            i += count
        elif b > 128:
            count = 257 - b
            if i < n:
                out.extend([data[i]] * count)
                i += 1
        # b == 128: no-op
    return bytes(out[:unpacked_size]), i


# ---------------------------------------------------------------------------
# Planar to chunky conversion
# ---------------------------------------------------------------------------

def _planar_to_chunky(planes, width, height, num_planes):
    """Convert Amiga bitplane buffers to a chunky (1 integer per pixel) image.

    planes: list of bytes/bytearray objects, one per bitplane
    Returns numpy array of shape (height, width) with values 0..(2^num_planes - 1)
    """
    row_bytes = ((width + 15) // 16) * 2
    dtype = np.uint8 if num_planes <= 8 else np.uint16
    result = np.zeros((height, width), dtype=dtype)

    bit_masks = np.array([128, 64, 32, 16, 8, 4, 2, 1], dtype=np.uint8)

    for plane_idx in range(num_planes):
        plane_arr = np.frombuffer(planes[plane_idx], dtype=np.uint8)
        plane_arr = plane_arr.reshape(height, row_bytes)
        bits = (plane_arr[:, :, np.newaxis] & bit_masks[np.newaxis, np.newaxis, :]) != 0
        bits_flat = bits.reshape(height, row_bytes * 8)[:, :width]
        result |= bits_flat.astype(dtype) << plane_idx

    return result


# ---------------------------------------------------------------------------
# Method 5: Byte Vertical Delta with Skips (Jim Kent's compression)
# ---------------------------------------------------------------------------

def _decode_vkplane(delta_data, plane_buffer, row_bytes, height):
    """Decode one bitplane of Method 5 (byte vertical delta with skips)."""
    src = 0
    n = len(delta_data)
    plen = len(plane_buffer)

    for col in range(row_bytes):
        if src >= n:
            break
        op_count = delta_data[src]
        src += 1
        if op_count == 0:
            continue

        row = 0
        for _ in range(op_count):
            if src >= n:
                break
            op = delta_data[src]
            src += 1

            if op == 0:
                if src + 1 >= n:
                    break
                count = delta_data[src]
                value = delta_data[src + 1]
                src += 2
                for _ in range(count):
                    dest = row * row_bytes + col
                    if dest < plen:
                        plane_buffer[dest] = value
                    row += 1
            elif op & 0x80:
                count = op & 0x7f
                for _ in range(count):
                    if src >= n:
                        break
                    dest = row * row_bytes + col
                    if dest < plen:
                        plane_buffer[dest] = delta_data[src]
                    src += 1
                    row += 1
            else:
                row += op


# ---------------------------------------------------------------------------
# Method 7: NewTek Video Toaster proprietary ANIM-7 (all 6 variants)
# Disassembled from Switcher.main LAB_1F01 / LAB_1F05
# ---------------------------------------------------------------------------

def _apply_dlta_method7(dlta_data, plane_buffers, row_bytes, bits):
    """Decode NewTek Video Toaster ANIM-7 delta across all bitplanes sequentially.

    ANHD.bits selects unit size and direction:
      0x00 = Word Horizontal (Anim7WH)
      0x01 = Long Horizontal (Anim7LH)
      0x10 = Word Vertical   (Anim7WV)
      0x11 = Long Vertical   (Anim7LV)
      0x40 = Byte Horizontal (Anim7BH)
      0x50 = Byte Vertical   (Anim7BV)
    """
    src = 0
    n = len(dlta_data)
    unpack_from = struct.unpack_from

    if bits in (0x40, 0x50):  # Byte Horizontal / Byte Vertical
        step = 1 if bits == 0x40 else row_bytes
        for plane in plane_buffers:
            pos = 0
            plen = len(plane)
            while src < n:
                op = unpack_from(">b", dlta_data, src)[0]
                src += 1
                if op == 0:
                    break
                if src + 2 > n:
                    return
                skip = unpack_from(">h", dlta_data, src)[0]
                src += 2
                pos += skip
                if op > 0:
                    if step == 1 and 0 <= pos and pos + op <= plen and src + op <= n:
                        plane[pos:pos + op] = dlta_data[src:src + op]
                        src += op
                        pos += op
                    else:
                        for _ in range(op):
                            if src >= n:
                                return
                            if 0 <= pos < plen:
                                plane[pos] = dlta_data[src]
                            src += 1
                            pos += step
                else:
                    if op == -1:
                        continue
                    if src >= n:
                        return
                    val = dlta_data[src]
                    src += 1
                    count = -op
                    if step == 1 and 0 <= pos and pos + count <= plen:
                        plane[pos:pos + count] = bytes([val]) * count
                        pos += count
                    else:
                        for _ in range(count):
                            if 0 <= pos < plen:
                                plane[pos] = val
                            pos += step

    elif bits in (0x00, 0x10):  # Word Horizontal / Word Vertical
        step = 2 if bits == 0x00 else row_bytes
        for plane in plane_buffers:
            pos = 0
            plen = len(plane)
            while src + 2 <= n:
                op = unpack_from(">h", dlta_data, src)[0]
                src += 2
                if op == 0:
                    break
                if src + 2 > n:
                    return
                skip = unpack_from(">h", dlta_data, src)[0]
                src += 2
                pos += skip * 2
                if op > 0:
                    byte_len = op * 2
                    if step == 2 and 0 <= pos and pos + byte_len <= plen and src + byte_len <= n:
                        plane[pos:pos + byte_len] = dlta_data[src:src + byte_len]
                        src += byte_len
                        pos += byte_len
                    else:
                        for _ in range(op):
                            if src + 2 > n:
                                return
                            if 0 <= pos and pos + 2 <= plen:
                                plane[pos:pos + 2] = dlta_data[src:src + 2]
                            src += 2
                            pos += step
                else:
                    if op == -1:
                        continue
                    if src + 2 > n:
                        return
                    val = dlta_data[src:src + 2]
                    src += 2
                    count = (-op) & 0xFFFF
                    if count == 0:
                        count = 65536
                    if step == 2 and 0 <= pos and pos + count * 2 <= plen:
                        plane[pos:pos + count * 2] = val * count
                        pos += count * 2
                    else:
                        for _ in range(count):
                            if 0 <= pos and pos + 2 <= plen:
                                plane[pos:pos + 2] = val
                            pos += step

    elif bits in (0x01, 0x11):  # Long Horizontal / Long Vertical
        step = 4 if bits == 0x01 else row_bytes
        for plane in plane_buffers:
            pos = 0
            plen = len(plane)
            while src + 2 <= n:
                op = unpack_from(">h", dlta_data, src)[0]
                src += 2
                if op == 0:
                    break
                if src + 2 > n:
                    return
                skip = unpack_from(">h", dlta_data, src)[0]
                src += 2
                pos += skip * 4
                if op > 0:
                    byte_len = op * 4
                    if step == 4 and 0 <= pos and pos + byte_len <= plen and src + byte_len <= n:
                        plane[pos:pos + byte_len] = dlta_data[src:src + byte_len]
                        src += byte_len
                        pos += byte_len
                    else:
                        for _ in range(op):
                            if src + 4 > n:
                                return
                            if 0 <= pos and pos + 4 <= plen:
                                plane[pos:pos + 4] = dlta_data[src:src + 4]
                            src += 4
                            pos += step
                else:
                    if op == -1:
                        continue
                    if src + 4 > n:
                        return
                    val = dlta_data[src:src + 4]
                    src += 4
                    count = (-op) & 0xFFFF
                    if count == 0:
                        count = 65536
                    if step == 4 and 0 <= pos and pos + count * 4 <= plen:
                        plane[pos:pos + count * 4] = val * count
                        pos += count * 4
                    else:
                        for _ in range(count):
                            if 0 <= pos and pos + 4 <= plen:
                                plane[pos:pos + 4] = val
                            pos += step


# ---------------------------------------------------------------------------
# Method 8: NewTek Video Toaster ANIM-8 reverse-order bulk block copy
# Disassembled from Switcher.main LAB_1F34 / LAB_1F38
# ---------------------------------------------------------------------------

def _apply_dlta_method8(dlta_data, plane_buffers):
    """Decode NewTek Video Toaster ANIM-8 bulk reverse-order copies."""
    depth = len(plane_buffers)
    hdr_size = 12 * depth
    if len(dlta_data) < hdr_size:
        return
    src = hdr_size
    n = len(dlta_data)

    for p_idx in range(depth):
        word_off, word_cnt, packed = struct.unpack_from(">III", dlta_data, p_idx * 12)
        if packed == 0:
            continue
        byte_cnt = word_cnt * 2
        plane = plane_buffers[p_idx]
        plen = len(plane)
        dst = word_off * 2 + byte_cnt
        s = src

        low = packed & 0xFFFF
        high = (packed >> 16) & 0xFFFF

        if low & 1:
            dst -= 2
            if s + 2 <= n and 0 <= dst and dst + 2 <= plen:
                plane[dst:dst + 2] = dlta_data[s:s + 2]
            s += 2

        for _ in range((low & ~1) // 2):
            dst -= 4
            if s + 4 <= n and 0 <= dst and dst + 4 <= plen:
                plane[dst:dst + 4] = dlta_data[s:s + 4]
            s += 4

        for _ in range(high):
            dst -= 52
            if s + 52 <= n and 0 <= dst and dst + 52 <= plen:
                plane[dst:dst + 52] = dlta_data[s:s + 52]
            s += 52

        src += byte_cnt


# ---------------------------------------------------------------------------
# IFF ANIM / ILBM Parser
# ---------------------------------------------------------------------------

class ToasterTransition:
    """Parses a Video Toaster effect file and provides transition compositing layers.

    Attributes:
        width:      pixel width of the effect
        height:     pixel height of the effect
        num_planes: bitplane depth
        num_frames: number of frames in the animation
        name:       filename of the loaded effect
    """

    def __init__(self, filepath, sweep_steps=30):
        self.filepath = Path(filepath)
        self.name = self.filepath.name
        self._raw_data = self.filepath.read_bytes()

        self.width = 0
        self.height = 0
        self.num_planes = 0
        self.num_frames = 0
        self.num_buffers = 2
        self._frames = []               # list of numpy arrays (chunky pixel data)
        self._cmap = None               # (N, 3) uint8 RGB palette if CMAP present
        self._row_bytes = 0
        self._max_val = 1
        self._is_gradient_map = False
        self._gradient_map = None
        self._sweep_steps = sweep_steps
        self._bg_value = None
        self._silhouette_value = None
        self._reveal_value = None
        self._effective_max_val = None
        self._is_dve = False
        self._dve_mode = None
        self._dve_glitch_roll = False
        self._dve_frames = []
        self._is_looping = False
        self._has_latch_column = False
        self._is_interlaced = False
        self._slow_fcount = 0
        self._med_fcount = 0
        self._fast_fcount = 0
        self._is_overlay = False
        self._is_color_alpha_overlay = False
        self._is_color_overlay = False
        self._is_flash_overlay = False
        self._is_keyed_overlay = False
        self._keyed_overlay_use_cmap = False
        self._is_luma_overlay = False
        self._luma_overlay_mode = "white_soft"
        self._swap_frame = 0
        self._color_swap_hard_cut = False
        self._total_jiffies = 0
        self._ops_seen = set()

        self._parse()

    def _parse(self):
        data = self._raw_data
        crud = _parse_crud_tags(data)
        self._is_looping = crud["is_looping"]
        self._has_latch_column = crud["has_latch"]
        self._is_interlaced = crud["is_interlaced"]
        self._slow_fcount = crud["slow_fcount"]
        self._med_fcount = crud["med_fcount"]
        self._fast_fcount = crud["fast_fcount"]
        chunk_id, chunk_size, offset = _read_chunk_header(data, 0)

        if chunk_id != b'FORM':
            raise ValueError(f"Not an IFF file: {self.name}")

        form_type = data[offset:offset + 4]
        offset += 4

        if form_type == b'ANIM':
            self._parse_anim(data, offset, chunk_size - 4)
        elif form_type == b'ILBM':
            self._parse_single_ilbm(data, offset, chunk_size - 4)
        else:
            raise ValueError(f"Unknown IFF form type: {form_type}")

    def _parse_raw_ilbm_frame(self, data, start, size):
        offset = start
        end = min(len(data), start + size)
        fr = {
            'bmhd': None,
            'anhd': None,
            'cmap': None,
            'body': None,
            'is_dlta': False,
        }
        while offset < end:
            chunk_id, chunk_size, data_offset = _read_chunk_header(data, offset)
            if chunk_id is None:
                break
            if chunk_id == b'BMHD':
                fr['bmhd'] = self._parse_bmhd(data, data_offset, chunk_size)
            elif chunk_id == b'ANHD':
                fr['anhd'] = self._parse_anhd(data, data_offset, chunk_size)
            elif chunk_id == b'CMAP' and data_offset + chunk_size <= len(data):
                fr['cmap'] = self._parse_cmap(data[data_offset:data_offset + chunk_size])
            elif chunk_id == b'BODY' and data_offset + chunk_size <= len(data):
                fr['body'] = data[data_offset:data_offset + chunk_size]
                fr['is_dlta'] = False
            elif chunk_id == b'DLTA' and data_offset + chunk_size <= len(data):
                fr['body'] = data[data_offset:data_offset + chunk_size]
                fr['is_dlta'] = True
            offset = _word_align(data_offset + chunk_size)
        return fr

    def _parse_anim(self, data, start, size):
        """Parse a FORM ANIM containing multiple FORM ILBM sub-forms."""
        offset = start
        end = min(len(data), start + size)

        raw_frames = []
        while offset < end:
            chunk_id, chunk_size, data_offset = _read_chunk_header(data, offset)
            if chunk_id is None:
                break
            if chunk_id == b'FORM' and data[data_offset:data_offset + 4] == b'ILBM':
                raw_frames.append(
                    self._parse_raw_ilbm_frame(data, data_offset + 4, chunk_size - 4)
                )
            offset = _word_align(data_offset + chunk_size)

        # Number of ring buffers comes from frame 1's ANHD interleave (0 => 2),
        # matching animatedeffects.a:BLDEF1.
        num_buffers = 2
        if len(raw_frames) > 1 and raw_frames[1]['anhd'] is not None:
            il = raw_frames[1]['anhd']['interleave']
            if il > 0:
                num_buffers = il
        self.num_buffers = num_buffers
        plane_buffers = [None] * num_buffers

        for frame_index, fr in enumerate(raw_frames):
            anhd = fr['anhd']
            bmhd = fr['bmhd']
            if anhd is not None and self._total_jiffies == 0 and anhd['abstime'] > 0:
                self._total_jiffies = anhd['abstime']
            if fr['cmap'] is not None and self._cmap is None:
                self._cmap = fr['cmap']
            if bmhd is not None:
                self.width = bmhd['w']
                self.height = bmhd['h']
                self.num_planes = bmhd['nPlanes']
                self._row_bytes = ((self.width + 15) // 16) * 2
                self._max_val = (1 << self.num_planes) - 1

            body_data = fr['body']
            if body_data is None:
                continue

            slot = frame_index % num_buffers
            if not fr['is_dlta']:
                planes = self._decode_body(body_data, bmhd)
                plane_buffers[slot] = planes
                if frame_index == 0 and _is_hardware_dve(self.width, self.height, self.num_planes, planes):
                    self._is_dve = True
                if self._is_dve:
                    self._dve_frames.append(_extract_dve_frame(planes, self._row_bytes))
                else:
                    self._frames.append(
                        _planar_to_chunky(planes, self.width, self.height, self.num_planes)
                    )
                continue

            if anhd is None:
                continue
            op = anhd['operation']
            if op not in (5, 7, 8):
                continue
            self._ops_seen.add((op, anhd['bits']))

            # Frames 1..num_buffers-1 have MakeFromPrev set in animatedeffects.a.
            if 0 < frame_index < num_buffers and plane_buffers[frame_index - 1] is not None:
                plane_buffers[slot] = [bytearray(p) for p in plane_buffers[frame_index - 1]]
            elif plane_buffers[slot] is None:
                plane_size = self._row_bytes * self.height
                plane_buffers[slot] = [bytearray(plane_size) for _ in range(self.num_planes)]

            if op == 5:
                self._apply_dlta_method5(body_data, plane_buffers[slot])
            elif op == 7:
                _apply_dlta_method7(body_data, plane_buffers[slot], self._row_bytes, anhd['bits'])
            elif op == 8:
                _apply_dlta_method8(body_data, plane_buffers[slot])

            if self._is_dve:
                self._dve_frames.append(_extract_dve_frame(plane_buffers[slot], self._row_bytes))
            else:
                self._frames.append(
                    _planar_to_chunky(plane_buffers[slot], self.width, self.height, self.num_planes)
                )

        if self._is_dve:
            self.num_frames = len(self._dve_frames)
            self._finalize_dve()
        elif len(self._frames) == 1 and self.num_planes > 1:
            self._is_gradient_map = True
            self._gradient_map = self._frames[0]
            self._generate_sweep_frames()
        else:
            self.num_frames = len(self._frames)
            if self.num_planes > 1 and self._frames:
                self._detect_render_mode()

    def _parse_single_ilbm(self, data, start, size):
        """Parse a standalone FORM ILBM (static dissolve map)."""
        offset = start
        end = min(len(data), start + size)

        bmhd = None
        body_data = None

        while offset < end:
            chunk_id, chunk_size, data_offset = _read_chunk_header(data, offset)
            if chunk_id is None:
                break
            if chunk_id == b'BMHD':
                bmhd = self._parse_bmhd(data, data_offset, chunk_size)
            elif chunk_id == b'CMAP' and data_offset + chunk_size <= len(data):
                self._cmap = self._parse_cmap(data[data_offset:data_offset + chunk_size])
            elif chunk_id == b'BODY' and data_offset + chunk_size <= len(data):
                body_data = data[data_offset:data_offset + chunk_size]
            offset = _word_align(data_offset + chunk_size)

        if bmhd is None or body_data is None:
            raise ValueError(f"ILBM missing BMHD or BODY: {self.name}")

        self.width = bmhd['w']
        self.height = bmhd['h']
        self.num_planes = bmhd['nPlanes']
        self._row_bytes = ((self.width + 15) // 16) * 2
        self._max_val = (1 << self.num_planes) - 1

        planes = self._decode_body(body_data, bmhd)
        chunky = _planar_to_chunky(planes, self.width, self.height, self.num_planes)

        if self.num_planes > 1:
            self._is_gradient_map = True
            self._gradient_map = chunky
            self._generate_sweep_frames()
        else:
            self._frames.append(chunky)
            self.num_frames = 1

    def _finalize_dve(self):
        if not self._dve_frames:
            return
        c0 = float((self._dve_frames[0][0] >= 64).mean())
        cl = float((self._dve_frames[-1][0] >= 64).mean())
        if c0 < 0.5 and cl >= 0.5:
            self._dve_mode = "in"
        elif c0 >= 0.5 and cl < 0.5:
            self._dve_mode = "out"
        else:
            self._dve_mode = "glitch"
            self._swap_frame = len(self._dve_frames) // 2
            ident_y = np.arange(_DVE_GRID_H, dtype=np.int32)
            self._dve_glitch_roll = any(
                int(np.abs(ym.astype(np.int32) - ident_y).max()) > 16
                for _, ym in self._dve_frames
            )

    def _detect_render_mode(self):
        if self._detect_color_alpha_overlay():
            return
        if self._detect_color_overlay():
            return
        if self._detect_low_plane_special_mode():
            return
        self._detect_shape_values()
        if self._is_overlay and self.num_planes == 2:
            self._is_luma_overlay = True
            self._luma_overlay_mode = "dropouts" if self._has_latch_column else "white_soft"
            return
        if self._bg_value is None and self._reveal_value is None and self._frames:
            max_seen = max(int(f.max()) for f in self._frames)
            if 0 < max_seen < self._max_val:
                self._effective_max_val = max_seen

    def _detect_low_plane_special_mode(self):
        """Handle 3- and 4-bitplane non-DVE special modes:
          - Keyed overlay wipes (bg0=0, bgl=1): bar glass *, jagged spin !, superhero !
          - Flash-flare transitions (bg0=0, bgl=0, peak mean >= 0.5): flare center, flare *, flarespin
          - Graphic overlays (bg0=0, bgl=0, peak mean < 0.5): viewfinder, sale fly in !, save spin in !
        """
        if self.num_planes not in (3, 4) or len(self._frames) < 2:
            return False
        bg0 = int(np.bincount(self._frames[0].ravel()).argmax())
        bgl = int(np.bincount(self._frames[-1].ravel()).argmax())

        if bg0 == 0 and bgl == 1:
            self._is_keyed_overlay = True
            self._bg_value = 0
            self._reveal_value = 1
            self._keyed_overlay_use_cmap = (
                self.num_planes == 4
                and _cmap_has_distinct_colors(self._cmap, 2, self._max_val)
            )
            return True

        if bg0 == 0 and bgl == 0 and self._max_val > 0:
            means = [float(f.mean()) / self._max_val for f in self._frames]
            best_idx = int(np.argmax(means))
            peak_mean = means[best_idx]
            if peak_mean <= 0.0:
                return False
            if peak_mean >= 0.50:
                self._is_flash_overlay = True
                self._swap_frame = best_idx
                return True
            self._is_luma_overlay = True
            self._is_overlay = True
            self._bg_value = 0
            if _cmap_has_distinct_colors(self._cmap, 1, self._max_val):
                if _cmap_entry_dark(self._cmap, 0):
                    self._luma_overlay_mode = "cmap_opaque"
                else:
                    self._luma_overlay_mode = "cmap_soft"
            else:
                self._luma_overlay_mode = "white_soft"
            return True

        return False

    def _detect_color_alpha_overlay(self):
        """Detect 8-bitplane 4+4 color+alpha overlays (e.g. kikibell)."""
        if self.num_planes != 8 or self._cmap is None or len(self._cmap) < 256 or len(self._frames) < 2:
            return False
        blocks = self._cmap[:256].reshape(16, 16, 3)
        if not np.all(blocks == blocks[:, 0:1, :]):
            return False
        self._is_color_alpha_overlay = True
        means = [float((f & 0x0F).mean()) for f in self._frames]
        self._swap_frame = int(np.argmax(means))
        return True

    def _detect_color_overlay(self):
        """Detect 5-8 bitplane Toaster 4000 palette color overlay transitions."""
        if self.num_planes < 5 or self._cmap is None or len(self._cmap) < (1 << self.num_planes) or len(self._frames) < 2:
            return False
        bg0 = int(np.bincount(self._frames[0].ravel()).argmax())
        bgl = int(np.bincount(self._frames[-1].ravel()).argmax())
        self._is_color_overlay = True
        self._bg_value = bg0
        if bgl != bg0:
            self._reveal_value = bgl
            return True
        covs = [float((f != bg0).mean()) for f in self._frames]
        self._swap_frame = int(np.argmax(covs))
        self._color_swap_hard_cut = covs[self._swap_frame] >= 0.90
        if not self._color_swap_hard_cut:
            self._is_overlay = True
        return True

    def _detect_shape_values(self):
        frame0 = self._frames[0]
        vals0, counts0 = np.unique(frame0, return_counts=True)
        last_frame = self._frames[-1]
        mid_frame = self._frames[len(self._frames) // 2]
        all_values = (
            set(vals0.tolist())
            | set(np.unique(last_frame).tolist())
            | set(np.unique(mid_frame).tolist())
        )
        if len(all_values) > 4:
            return

        self._bg_value = int(vals0[np.argmax(counts0)])
        other_vals = [v for v in all_values if v != self._bg_value]
        if not other_vals:
            return

        last_vals, last_counts = np.unique(last_frame, return_counts=True)
        last_dist = dict(zip(last_vals.tolist(), last_counts.tolist()))
        reveal = max(other_vals, key=lambda v: last_dist.get(v, 0))
        silhouette = min(other_vals, key=lambda v: last_dist.get(v, 0))

        if last_dist.get(reveal, 0) < (self.width * self.height) // 3:
            self._is_overlay = True
            self._reveal_value = None
            self._silhouette_value = None
            return

        if len(other_vals) >= 2 and reveal != silhouette:
            self._reveal_value = reveal
            self._silhouette_value = silhouette

    def _parse_bmhd(self, data, offset, size):
        fields = struct.unpack(">HHhhBBBBHBBhh", data[offset:offset + 20])
        return {
            'w': fields[0], 'h': fields[1],
            'x': fields[2], 'y': fields[3],
            'nPlanes': fields[4], 'masking': fields[5],
            'compression': fields[6], 'pad1': fields[7],
            'transparentColor': fields[8],
            'xAspect': fields[9], 'yAspect': fields[10],
            'pageWidth': fields[11], 'pageHeight': fields[12],
        }

    def _parse_anhd(self, data, offset, size):
        if size < 10:
            return {'operation': 0, 'interleave': 0, 'bits': 0, 'abstime': 0, 'reltime': 0}
        fields = struct.unpack(">BBHHhh", data[offset:offset + 10])
        abstime = 0
        reltime = 0
        if size >= 18:
            abstime, reltime = struct.unpack(">II", data[offset + 10:offset + 18])
        interleave = data[offset + 18] if size >= 19 else 0
        bits = struct.unpack(">I", data[offset + 20:offset + 24])[0] if size >= 24 else 0
        return {
            'operation': fields[0],
            'mask': fields[1],
            'w': fields[2], 'h': fields[3],
            'x': fields[4], 'y': fields[5],
            'abstime': abstime,
            'reltime': reltime,
            'interleave': interleave,
            'bits': bits,
        }

    def _parse_cmap(self, data):
        n = len(data) // 3
        if n == 0:
            return None
        return np.frombuffer(data[:n * 3], dtype=np.uint8).reshape(n, 3).copy()

    def _decode_body(self, body_data, bmhd):
        """Decode a standard ILBM BODY into separate bitplane buffers."""
        row_bytes = ((bmhd['w'] + 15) // 16) * 2
        height = bmhd['h']
        num_planes = bmhd['nPlanes']
        masking = bmhd['masking']
        plane_size = row_bytes * height

        planes = [bytearray(plane_size) for _ in range(num_planes)]

        if bmhd['compression'] == 1:
            src_offset = 0
            for y in range(height):
                for p in range(num_planes):
                    row_data, src_offset = _unpack_byterun1_streaming(
                        body_data, src_offset, row_bytes
                    )
                    dest_offset = y * row_bytes
                    planes[p][dest_offset:dest_offset + row_bytes] = row_data[:row_bytes]
                if masking == 1:
                    _, src_offset = _unpack_byterun1_streaming(
                        body_data, src_offset, row_bytes
                    )
        elif bmhd['compression'] == 0:
            src_offset = 0
            for y in range(height):
                for p in range(num_planes):
                    dest_offset = y * row_bytes
                    planes[p][dest_offset:dest_offset + row_bytes] = \
                        body_data[src_offset:src_offset + row_bytes]
                    src_offset += row_bytes
                if masking == 1:
                    src_offset += row_bytes
        else:
            raise ValueError(f"Unknown compression type: {bmhd['compression']}")

        return planes

    def _generate_sweep_frames(self):
        """Generate virtual frames from a gradient map via normalized threshold sweep."""
        gradient = self._gradient_map.astype(np.float32)
        steps = self._sweep_steps
        min_v = float(gradient.min())
        max_v = float(gradient.max())
        dtype = np.uint8 if self._max_val <= 255 else np.uint16
        self._frames = []

        for i in range(steps):
            if steps <= 1 or i == steps - 1:
                alpha = np.full(gradient.shape, self._max_val, dtype=dtype)
            elif i == 0:
                alpha = np.zeros(gradient.shape, dtype=dtype)
            else:
                t = i / (steps - 1)
                threshold = min_v + t * (max_v - min_v)
                alpha = (gradient <= threshold).astype(dtype) * self._max_val
            self._frames.append(alpha)

        self.num_frames = steps

    def _apply_dlta_method5(self, dlta_data, plane_buffers):
        if len(dlta_data) < 64:
            return
        pointers = struct.unpack(">16I", dlta_data[:64])
        for plane_idx in range(min(self.num_planes, 8)):
            plane_offset = pointers[plane_idx]
            if 0 < plane_offset < len(dlta_data):
                _decode_vkplane(
                    dlta_data[plane_offset:],
                    plane_buffers[plane_idx],
                    self._row_bytes,
                    self.height,
                )

    # -------------------------------------------------------------------
    # Public API
    # -------------------------------------------------------------------

    def get_frame_raw(self, frame_index):
        """Get raw chunky pixel data for a frame."""
        if frame_index < 0 or frame_index >= self.num_frames:
            raise IndexError(f"Frame {frame_index} out of range (0..{self.num_frames - 1})")
        return self._frames[frame_index]

    @property
    def has_dve(self):
        """True if this effect is a 3-bitplane Video Toaster Hardware DVE warp."""
        return self._is_dve

    @property
    def dve_mode(self):
        """Hardware DVE direction: 'in', 'out', 'glitch', or None."""
        return self._dve_mode

    @property
    def has_silhouette(self):
        """True if this effect has black silhouette regions."""
        return (
            self._reveal_value is not None
            and not self._is_color_overlay
            and not self._is_keyed_overlay
        )

    @property
    def has_color_overlay(self):
        """True if this effect carries an RGB/RGBA overlay layer."""
        return (
            self._is_color_alpha_overlay
            or self._is_color_overlay
            or self._is_flash_overlay
            or self._is_keyed_overlay
            or self._is_luma_overlay
        )

    @property
    def is_overlay(self):
        """True if this effect plays as a crossfading overlay (e.g. snowfall)."""
        return self._is_overlay

    @property
    def is_looping(self):
        """True if NewTek TagLoopAnims=1 (live-video looping filter, not A->B wipe)."""
        return self._is_looping

    @property
    def mode_summary(self):
        """Short human-readable summary of codec and rendering mode."""
        if self._is_gradient_map:
            codec = "ILBM gradient"
        else:
            ops = sorted(set(op for op, _ in self._ops_seen))
            codec = "ANIM op" + "/".join(str(o) for o in ops) if ops else "ANIM"
            if self.num_buffers != 2:
                codec += f" {self.num_buffers}buf"
        if self._is_dve:
            kind = f"DVE {self._dve_mode}"
        elif self._is_color_alpha_overlay:
            kind = "4+4 color+alpha"
        elif self._is_flash_overlay:
            kind = "flash flare"
        elif self._is_keyed_overlay:
            kind = "keyed overlay"
        elif self._is_luma_overlay:
            kind = "luma overlay"
        elif self._is_color_overlay:
            kind = "color overlay"
        elif self.has_silhouette:
            kind = "silhouette"
        elif self._is_overlay:
            kind = "overlay"
        else:
            kind = "matte"
        return f"{codec} | {self.width}x{self.height}x{self.num_planes} | {kind}"

    @property
    def is_interlaced(self):
        """True if effect stores 30fps interlaced frames (TagInterlaced=1 or height >= 480)."""
        return self._is_interlaced or self.height >= 480

    @property
    def fields_per_frame(self):
        """Resolved 60Hz NTSC field hold count per animation frame."""
        if self._is_gradient_map:
            return 2
        base = self._total_jiffies if self._total_jiffies > 0 else self.num_frames
        if base <= 0:
            return 1
        fpf = 1
        if self._med_fcount > 2:
            fpf = self._med_fcount
        elif self._fast_fcount > 1:
            fpf = self._fast_fcount
        if self.is_interlaced and fpf < 2:
            fpf = 2
        if fpf == 1 and base < 60:
            fpf = self._med_fcount if self._med_fcount >= 2 else 2
        return fpf

    @property
    def duration_seconds(self):
        """Native playback duration in seconds (60Hz NTSC fields / 60)."""
        if self._is_gradient_map:
            steps = self.num_frames if self.num_frames > 0 else self._sweep_steps
            return (steps * 2) / 60.0
        base = self._total_jiffies if self._total_jiffies > 0 else self.num_frames
        return (base * self.fields_per_frame) / 60.0

    def apply_dve(self, arr_a, arr_b, frame_index):
        """Apply Hardware DVE warp for frame_index to uint8 RGB arrays (H, W, 3)."""
        if not self._is_dve:
            raise ValueError("apply_dve called on non-DVE transition")
        if frame_index < 0 or frame_index >= self.num_frames:
            raise IndexError(f"Frame {frame_index} out of range (0..{self.num_frames - 1})")

        x_code, y_map = self._dve_frames[frame_index]
        h, w = arr_a.shape[:2]

        if self._dve_mode == "out":
            bg, fg = arr_b, arr_a
        elif self._dve_mode == "glitch":
            if not self._dve_glitch_roll:
                t = frame_index / (self.num_frames - 1) if self.num_frames > 1 else 1.0
                if t <= 0.0:
                    bg = fg = arr_a
                elif t >= 1.0:
                    bg = fg = arr_b
                else:
                    blended = (
                        arr_a.astype(np.float32) * (1.0 - t)
                        + arr_b.astype(np.float32) * t
                    ).astype(np.uint8)
                    bg = fg = blended
            elif frame_index >= self._swap_frame:
                bg, fg = arr_b, arr_b
            else:
                bg, fg = arr_a, arr_a
        else:
            bg, fg = arr_a, arr_b

        fx = (np.arange(w, dtype=np.int32) * _DVE_GRID_W * 256) // w
        cell_idx = np.minimum(fx >> 8, _DVE_GRID_W - 1)
        frac_x = fx & 255

        fy = (np.arange(h, dtype=np.int32) * _DVE_GRID_H * 256) // h
        row_idx = np.minimum(fy >> 8, _DVE_GRID_H - 1)
        frac_y = fy & 255

        v0 = np.clip(y_map[row_idx].astype(np.int32), 0, _DVE_GRID_H - 1)
        v1 = np.clip(y_map[np.minimum(row_idx + 1, _DVE_GRID_H - 1)].astype(np.int32), 0, _DVE_GRID_H - 1)
        v_fixed = np.where(np.abs(v1 - v0) <= 4, v0 * 256 + (v1 - v0) * frac_y, v0 * 256 + frac_y)
        sy = np.clip((v_fixed * (h - 1) + (_DVE_GRID_H - 1) * 128) // ((_DVE_GRID_H - 1) * 256), 0, h - 1)

        xc_rows = x_code[row_idx]
        xc = xc_rows[:, cell_idx]
        xc_next = xc_rows[:, np.minimum(cell_idx + 1, _DVE_GRID_W - 1)]

        u0 = np.clip(_DVE_X_ORIGIN - xc.astype(np.int32), 0, _DVE_GRID_W)
        u1 = np.clip(_DVE_X_ORIGIN - xc_next.astype(np.int32), 0, _DVE_GRID_W)
        interp_ok = (xc_next >= 64) & (np.abs(u1 - u0) <= 8)
        u_fixed = np.where(interp_ok, u0 * 256 + (u1 - u0) * frac_x[None, :], u0 * 256 + frac_x[None, :])
        sx = np.clip((u_fixed * (w - 1) + _DVE_GRID_W * 128) // (_DVE_GRID_W * 256), 0, w - 1)

        out = bg.copy()
        m_vid = xc >= 64
        if m_vid.any():
            warped = fg[sy[:, None], sx]
            out[m_vid] = warped[m_vid]

        m_sh = (xc >= 1) & (xc <= 7)
        if m_sh.any():
            keep = (10 - xc[m_sh]).astype(np.uint16)[:, None]
            out[m_sh] = ((bg[m_sh].astype(np.uint16) * keep) // 10).astype(np.uint8)

        m_mat = (xc >= 16) & (xc <= 23)
        if m_mat.any():
            out[m_mat] = _SMPTE_MATTE_COLORS[xc[m_mat] - 16]

        return out

    def get_alpha(self, frame_index):
        """Get a normalized alpha map (0.0 = A, 1.0 = B) for a frame."""
        alpha, _, _ = self.get_frame_layers(frame_index)
        return alpha

    def get_alpha_and_silhouette(self, frame_index):
        """Get (alpha, silhouette) float32 masks for three-way compositing."""
        alpha, silhouette, _ = self.get_frame_layers(frame_index)
        return alpha, silhouette

    def get_overlay(self, frame_index):
        """Get color overlay as uint8 RGBA array (height, width, 4), or None."""
        _, _, overlay = self.get_frame_layers(frame_index)
        return overlay

    def get_frame_layers(self, frame_index):
        """Return (alpha, silhouette, overlay_rgba) for compositing.

        - alpha:        float32 (H, W) in 0.0..1.0 (0=A, 1=B)
        - silhouette:   float32 (H, W) in 0.0..1.0 (1=black silhouette)
        - overlay_rgba: uint8 (H, W, 4) non-premultiplied RGBA overlay, or None
        """
        if self._is_dve:
            x_code, _ = self._dve_frames[frame_index]
            zeros = np.zeros(x_code.shape, dtype=np.float32)
            if self._dve_mode == "out":
                alpha = (x_code < 64).astype(np.float32)
            elif self._dve_mode == "glitch":
                alpha = np.full(x_code.shape, 1.0 if frame_index >= self._swap_frame else 0.0, dtype=np.float32)
            else:
                alpha = (x_code >= 64).astype(np.float32)
            return alpha, zeros, None

        raw = self.get_frame_raw(frame_index)
        zeros = np.zeros(raw.shape, dtype=np.float32)

        if self._is_color_alpha_overlay:
            bg_a = 1.0 if frame_index >= self._swap_frame else 0.0
            alpha = np.full(raw.shape, bg_a, dtype=np.float32)
            overlay = np.zeros((self.height, self.width, 4), dtype=np.uint8)
            overlay[:, :, :3] = self._cmap[raw]
            overlay[:, :, 3] = ((raw & 0x0F) * 17).astype(np.uint8)
            return alpha, zeros, overlay

        if self._is_flash_overlay:
            bg_a = 1.0 if frame_index >= self._swap_frame else 0.0
            alpha = np.full(raw.shape, bg_a, dtype=np.float32)
            overlay = np.zeros((self.height, self.width, 4), dtype=np.uint8)
            denom = max(self._max_val, 1)
            oa = ((raw.astype(np.uint32) * 255 + denom // 2) // denom).astype(np.uint8)
            overlay[:, :, :3] = 255
            overlay[:, :, 3] = oa
            return alpha, zeros, overlay

        if self._is_keyed_overlay:
            bg_val = 0 if self._bg_value is None else self._bg_value
            rev_val = 1 if self._reveal_value is None else self._reveal_value
            alpha = np.where(raw == rev_val, 1.0, np.where(raw == bg_val, 0.0, 0.5)).astype(np.float32)
            fg_mask = (raw != bg_val) & (raw != rev_val)
            overlay = np.zeros((self.height, self.width, 4), dtype=np.uint8)
            if self._keyed_overlay_use_cmap and self._cmap is not None:
                clipped = np.minimum(raw, len(self._cmap) - 1)
                overlay[:, :, :3] = self._cmap[clipped]
                overlay[:, :, 3] = np.where(fg_mask, 255, 0).astype(np.uint8)
            else:
                denom = max(self._max_val - 1, 1)
                oa = np.where(
                    fg_mask,
                    ((np.maximum(raw.astype(np.int32) - 1, 0) * 220) // denom),
                    0,
                ).astype(np.uint8)
                overlay[:, :, :3] = 255
                overlay[:, :, 3] = oa
            return alpha, zeros, overlay

        if self._is_luma_overlay:
            t = frame_index / (self.num_frames - 1) if self.num_frames > 1 else 1.0
            alpha = np.full(raw.shape, t, dtype=np.float32)
            bg_val = 0 if self._bg_value is None else self._bg_value
            fg_mask = raw != bg_val
            overlay = np.zeros((self.height, self.width, 4), dtype=np.uint8)
            denom = max(self._max_val, 1)
            if self._luma_overlay_mode == "cmap_opaque" and self._cmap is not None:
                clipped = np.minimum(raw, len(self._cmap) - 1)
                overlay[:, :, :3] = self._cmap[clipped]
                overlay[:, :, 3] = np.where(fg_mask, 255, 0).astype(np.uint8)
            elif self._luma_overlay_mode == "cmap_soft" and self._cmap is not None:
                clipped = np.minimum(raw, len(self._cmap) - 1)
                overlay[:, :, :3] = self._cmap[clipped]
                oa = ((raw.astype(np.uint32) * 255 + denom // 2) // denom).astype(np.uint8)
                overlay[:, :, 3] = np.where(fg_mask, oa, 0).astype(np.uint8)
            elif self._luma_overlay_mode == "dropouts":
                # Video Toaster VHS dropouts: v=1 crisp white streaks, v=2 black speckles,
                # v=3 is the off-screen x=0 video-latch control strip (skip).
                m1 = raw == 1
                m2 = raw == 2
                overlay[m1] = (255, 255, 255, 255)
                overlay[m2] = (0, 0, 0, 255)
            else:
                overlay[:, :, :3] = 255
                oa = ((raw.astype(np.uint32) * 255 + denom // 2) // denom).astype(np.uint8)
                overlay[:, :, 3] = np.where(fg_mask, oa, 0).astype(np.uint8)
            return alpha, zeros, overlay

        if self._is_color_overlay:
            if self._reveal_value is not None:
                alpha = (raw == self._reveal_value).astype(np.float32)
                fg_mask = (raw != self._bg_value) & (raw != self._reveal_value)
            else:
                if self._color_swap_hard_cut:
                    bg_a = 1.0 if frame_index >= self._swap_frame else 0.0
                elif self.num_frames > 1:
                    bg_a = frame_index / (self.num_frames - 1)
                else:
                    bg_a = 1.0
                alpha = np.full(raw.shape, bg_a, dtype=np.float32)
                fg_mask = raw != self._bg_value
            overlay = np.zeros((self.height, self.width, 4), dtype=np.uint8)
            clipped = np.minimum(raw, len(self._cmap) - 1)
            overlay[:, :, :3] = self._cmap[clipped]
            overlay[:, :, 3] = np.where(fg_mask, 255, 0).astype(np.uint8)
            return alpha, zeros, overlay

        if self._reveal_value is not None:
            alpha = (raw == self._reveal_value).astype(np.float32)
            silhouette = ((raw != self._bg_value) & (raw != self._reveal_value)).astype(np.float32)
            return alpha, silhouette, None

        if self._bg_value is not None:
            if self._is_overlay:
                t = frame_index / (self.num_frames - 1) if self.num_frames > 1 else 1.0
                alpha = np.where(raw != self._bg_value, 1.0, t).astype(np.float32)
            else:
                alpha = (raw != self._bg_value).astype(np.float32)
            return alpha, zeros, None

        matte_max = self._effective_max_val if self._effective_max_val else max(self._max_val, 1)
        alpha = np.clip(raw.astype(np.float32) / matte_max, 0.0, 1.0)
        return alpha, zeros, None

    def get_alpha_image(self, frame_index):
        """Get alpha map as a PIL Image (mode 'L', 0-255)."""
        if Image is None:
            raise ImportError("Pillow is required for get_alpha_image()")
        alpha = self.get_alpha(frame_index)
        return Image.fromarray((alpha * 255).astype(np.uint8), mode='L')

    def get_alpha_surface(self, frame_index):
        """Get alpha map as a pygame Surface (grayscale, 8-bit)."""
        import pygame
        alpha = self.get_alpha(frame_index)
        scaled = (alpha * 255).astype(np.uint8)
        rgb = np.stack([scaled, scaled, scaled], axis=-1)
        return pygame.surfarray.make_surface(np.transpose(rgb, (1, 0, 2)))


# ---------------------------------------------------------------------------
# ToasterSlideshow: ready-to-use pygame slideshow transition helper
# ---------------------------------------------------------------------------

class ToasterSlideshow:
    """Helper for using Video Toaster transitions in a pygame slideshow."""

    def __init__(self, effects_dir, screen_size, fps=30, transition_duration=1.0):
        import pygame
        self._pygame = pygame

        self.effects_dir = Path(effects_dir)
        self.screen_w, self.screen_h = screen_size
        self.fps = fps
        self.transition_duration = transition_duration

        self._effect_names = []
        self._failed = set()
        self._scan_effects()

        self.transitioning = False
        self._current_effect = None
        self._start_time = None
        self._img_a = None
        self._img_b = None
        self._result_surface = None
        self._effect_index = 0

    def _scan_effects(self):
        if not self.effects_dir.exists():
            return
        for f in sorted(self.effects_dir.iterdir()):
            if f.is_dir() or f.suffix == '.i' or f.name.endswith('.i'):
                continue
            self._effect_names.append(f.name)

    def _get_effect(self, name):
        if name in self._failed:
            return None
        path = self.effects_dir / name
        try:
            tx = ToasterTransition(path)
            if tx.num_frames > 0:
                return tx
        except Exception:
            pass
        self._failed.add(name)
        return None

    @property
    def available_effects(self):
        return list(self._effect_names)

    def start_transition(self, img_a, img_b, effect_name=None):
        import random

        if not self._effect_names:
            raise RuntimeError("No effects found")

        if effect_name is None:
            for _ in range(len(self._effect_names)):
                name = self._effect_names[self._effect_index % len(self._effect_names)]
                self._effect_index += 1
                tx = self._get_effect(name)
                if tx is not None:
                    effect_name = name
                    break
            else:
                raise RuntimeError("No valid effects found")
        elif effect_name == 'random':
            for _ in range(min(20, len(self._effect_names))):
                name = random.choice(self._effect_names)
                tx = self._get_effect(name)
                if tx is not None:
                    effect_name = name
                    break
            else:
                raise RuntimeError("No valid effects found")
        else:
            tx = self._get_effect(effect_name)
            if tx is None:
                raise KeyError(f"Failed to load effect: {effect_name}")

        self._current_effect = tx
        self._img_a = self._pygame.transform.smoothscale(img_a, (self.screen_w, self.screen_h))
        self._img_b = self._pygame.transform.smoothscale(img_b, (self.screen_w, self.screen_h))
        self._result_surface = self._pygame.Surface((self.screen_w, self.screen_h))
        self._start_time = None
        self.transitioning = True

    def update(self):
        if not self.transitioning:
            return self._img_b

        from time import time
        now = time()
        if self._start_time is None:
            self._start_time = now

        effect = self._current_effect
        duration = effect.duration_seconds if effect.duration_seconds > 0 else self.transition_duration

        t = (now - self._start_time) / duration
        if t >= 1.0:
            self.transitioning = False
            final = self._img_b
            self._current_effect = None
            self._img_a = None
            self._result_surface = None
            return final

        effect_frame = min(int(t * effect.num_frames), effect.num_frames - 1)

        if effect.has_dve:
            arr_a = np.transpose(self._pygame.surfarray.pixels3d(self._img_a), (1, 0, 2)).copy()
            arr_b = np.transpose(self._pygame.surfarray.pixels3d(self._img_b), (1, 0, 2)).copy()
            warped = effect.apply_dve(arr_a, arr_b, effect_frame)
            self._pygame.surfarray.blit_array(self._result_surface, np.transpose(warped, (1, 0, 2)))
            return self._result_surface

        alpha, silhouette, overlay = effect.get_frame_layers(effect_frame)

        def _scale_mask(mask):
            if Image is not None:
                img = Image.fromarray((mask * 255).astype(np.uint8), mode='L')
                img = img.resize((self.screen_w, self.screen_h), Image.BILINEAR)
                return np.array(img).astype(np.float32) / 255.0
            y_idx = np.clip((np.arange(self.screen_h) * mask.shape[0] / self.screen_h).astype(int), 0, mask.shape[0] - 1)
            x_idx = np.clip((np.arange(self.screen_w) * mask.shape[1] / self.screen_w).astype(int), 0, mask.shape[1] - 1)
            return mask[np.ix_(y_idx, x_idx)]

        alpha_scaled = _scale_mask(alpha)
        arr_a = self._pygame.surfarray.pixels3d(self._img_a)
        arr_b = self._pygame.surfarray.pixels3d(self._img_b)

        a = alpha_scaled.T[:, :, np.newaxis]
        blended = arr_a * (1.0 - a) + arr_b * a

        if effect.has_silhouette:
            sil_scaled = _scale_mask(silhouette)
            s = sil_scaled.T[:, :, np.newaxis]
            blended = blended * (1.0 - s)

        if overlay is not None:
            if Image is not None:
                ov_img = Image.fromarray(overlay, mode='RGBA').resize(
                    (self.screen_w, self.screen_h), Image.NEAREST
                )
                ov_arr = np.array(ov_img, dtype=np.float32)  # (h, w, 4)
            else:
                y_idx = np.clip((np.arange(self.screen_h) * overlay.shape[0] / self.screen_h).astype(int), 0, overlay.shape[0] - 1)
                x_idx = np.clip((np.arange(self.screen_w) * overlay.shape[1] / self.screen_w).astype(int), 0, overlay.shape[1] - 1)
                ov_arr = overlay[np.ix_(y_idx, x_idx)].astype(np.float32)
            ov_rgb = np.transpose(ov_arr[:, :, :3], (1, 0, 2))
            ov_a = (ov_arr[:, :, 3].T / 255.0)[:, :, np.newaxis]
            blended = blended * (1.0 - ov_a) + ov_rgb * ov_a

        blended = blended.astype(np.uint8)
        del arr_a, arr_b

        self._pygame.surfarray.blit_array(self._result_surface, blended)
        return self._result_surface


# ---------------------------------------------------------------------------
# Standalone transition blending with PIL only (no pygame needed)
# ---------------------------------------------------------------------------

def blend_pil(img_a, img_b, transition, frame_index):
    """Blend two PIL Images using a ToasterTransition frame."""
    if Image is None:
        raise ImportError("Pillow required")

    target_size = img_a.size
    img_b_resized = img_b.resize(target_size, Image.BILINEAR)

    if transition.has_dve:
        arr_a = np.array(img_a.convert("RGB"), dtype=np.uint8)
        arr_b = np.array(img_b_resized.convert("RGB"), dtype=np.uint8)
        out = transition.apply_dve(arr_a, arr_b, frame_index)
        return Image.fromarray(out, mode="RGB")

    alpha, silhouette, overlay = transition.get_frame_layers(frame_index)

    alpha_img = Image.fromarray((alpha * 255).astype(np.uint8), mode='L')
    alpha_img = alpha_img.resize(target_size, Image.BILINEAR)
    result = Image.composite(img_b_resized, img_a, alpha_img)

    if transition.has_silhouette:
        sil_img = Image.fromarray((silhouette * 255).astype(np.uint8), mode='L')
        sil_img = sil_img.resize(target_size, Image.BILINEAR)
        black = Image.new('RGB', target_size, (0, 0, 0))
        result = Image.composite(black, result, sil_img)

    if overlay is not None:
        ov_img = Image.fromarray(overlay, mode='RGBA').resize(target_size, Image.NEAREST)
        result = Image.alpha_composite(result.convert('RGBA'), ov_img).convert('RGB')

    return result


# ---------------------------------------------------------------------------
# CLI: extract transition frames to PNGs for inspection
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import os
    import sys

    if len(sys.argv) < 2:
        print("Usage: python toaster_transition.py <effect_file> [output_dir]")
        print("  Extracts all frames as PNG files for inspection.")
        print()
        print("Examples:")
        print('  python toaster_transition.py "effects/kiki wave"')
        print('  python toaster_transition.py "effects/kikibell" /tmp/kikibell_frames')
        sys.exit(1)

    effect_path = sys.argv[1]
    output_dir = sys.argv[2] if len(sys.argv) > 2 else "frames_out"

    tx = ToasterTransition(effect_path)
    print(f"Effect: {tx.name}")
    print(f"Info:   {tx.mode_summary}")
    print(f"Frames: {tx.num_frames} ({tx.duration_seconds:.2f}s)")

    os.makedirs(output_dir, exist_ok=True)

    if Image is None:
        print("Pillow not installed, cannot save PNGs")
        sys.exit(1)

    # Render composited preview against test patterns so silhouette & color overlays show clearly
    w, h = max(tx.width, 384), max(tx.height, 241)
    img_a = Image.new("RGB", (w, h), (220, 180, 40))
    img_b = Image.new("RGB", (w, h), (30, 110, 210))
    for i in range(tx.num_frames):
        img = blend_pil(img_a, img_b, tx, i)
        out_path = os.path.join(output_dir, f"frame_{i:04d}.png")
        img.save(out_path)

    print(f"Done. {tx.num_frames} frames written to {output_dir}/")

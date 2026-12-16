# Amiga Video Toaster ANIM Reference Decoder

A canonical, zero-dependency **pure-Python** reference implementation, format specification, and clean-room test suite for decoding every **NewTek Amiga Video Toaster (2.0 / 3.1 / 4000)** IFF `ANIM` and `ILBM` transition effect.

This repository contains **only original code, documentation, and clean-room synthetic sample files** (`samples/`). No copyrighted NewTek binaries are included, and the interactive demo can run either on the included `samples/` suite or against any local directory of authentic Video Toaster effects.

---

## Quick Start

Python environments are managed with [`uv`](https://docs.astral.sh/uv/), while the core decoder (`toaster_anim.py`) and test suite (`tests/`) require **only Python 3.10+ standard library** (zero third-party packages).

```bash
# Run the full 22-sample reference test suite (stdlib only, zero installs)
python3 -m unittest discover -s tests -v

# Inspect any ANIM/ILBM file with the pure-Python CLI
python3 toaster_anim.py samples/18_dve_in_shadow_smpte.anim

# Export blended RGB frames as Netpbm PPM (still zero external deps)
python3 toaster_anim.py samples/13_color_alpha_4plus4.anim --ppm-dir /tmp/frames

# Regenerate all 22 reference samples deterministically
python3 tools/generate_samples.py
```

### Interactive Demo (Optional `demo` Extra)

```bash
# Run interactive viewer on the 22 included reference samples
uv run --extra demo python toaster_demo.py

# Point the demo at a directory of official NewTek Video Toaster effects
# (flat directory or subdirectories like wipes/, overlays/, decorative_frames/)
uv run --extra demo python toaster_demo.py /path/to/effects

# With custom images, filters, or headless 4x3 contact-sheet rendering
uv run --extra demo python toaster_demo.py photo1.jpg photo2.jpg /path/to/effects
uv run --extra demo python toaster_demo.py --filter dve
uv run --extra demo python toaster_demo.py --sheets /tmp/sheets
```

**Demo controls:** `LEFT`/`RIGHT` prev/next • `ENTER` replay • `SPACE`/`R` random • `TAB` cycle category • `P` pause • `A` auto-play • `+`/`-` speed • `I` toggle HUD • `F` fullscreen • `Q`/`ESC` quit.

---

## Repository Layout

```text
toaster_anim.py             Pure-Python (stdlib-only) canonical decoder & RGB24 compositor
toaster_transition.py       Optional NumPy / Pillow / Pygame accelerated wrapper
toaster_demo.py             Interactive demo & headless contact-sheet renderer
tools/generate_samples.py   Pure-Python IFF/ANIM/ILBM/DVE/CrUD encoder for samples/
samples/                    22 original clean-room reference fixtures (~212 KB total)
tests/test_reference_decoder.py  Reference tests (stdlib unittest + NumPy parity check)
pyproject.toml              uv project metadata (0 core dependencies)
```

---

## Video Toaster IFF / ANIM Format Specification

Every Video Toaster transition file is an Electronic Arts **IFF-85** container (big-endian, all chunks padded to even byte boundaries) starting with either `FORM ANIM` (multi-frame delta animation) or `FORM ILBM` (single-frame static dissolve gradient map). Authentic Video Toaster files often append two additional top-level FORMs after the main `FORM ANIM`:

```text
[FORM ANIM]                  Main animation (sub-FORM ILBM frames 0..N-1)
  ├── [FORM ILBM]  Frame 0   BMHD + CMAP + (optional ANHD) + BODY
  ├── [FORM ILBM]  Frame 1   ANHD (abstime, interleave, op, bits) + DLTA
  ├── [FORM ILBM]  Frame 2   ANHD + DLTA
  └── ...
[FORM ILBM]  (optional)      80x50x3 Switcher thumbnail button icon
[FORM CrUD]  (optional)      NewTek crouton metadata (TYPE, LIBS, TAGS)
```

> **Important:** Stop animation parsing at the byte boundary of the first `FORM ANIM` so an appended `FORM ILBM` Switcher icon is never misread as an animation frame.

---

### 1. Core Chunks

#### `BMHD` (Bitmap Header, 20 bytes)
| Offset | Type | Field | Meaning |
| ---: | --- | --- | --- |
| 0 | `uint16` | `w`, `h` | Width and height in pixels (typically `384×241`, `768×241`, or `768×482`) |
| 4 | `int16` | `x`, `y` | Origin offset (usually 0, 0) |
| 8 | `uint8` | `nPlanes` | Bitplane depth (`1..8`) |
| 9 | `uint8` | `masking` | `0` = none, `1` = 1 interleaved mask plane per scanline (must be skipped!) |
| 10 | `uint8` | `compression` | `0` = uncompressed, `1` = ByteRun1 (PackBits) |
| 12 | `uint16` | `transparentColor` | Transparent color index |

Amiga bitplane scanlines are padded to **16-bit word boundaries**:
```text
row_bytes = ((width + 15) // 16) * 2
```

#### `CMAP` (Color Map)
`3 × N` bytes of 8-bit `(R, G, B)` triples. In Video Toaster files, `CMAP` is used both for color overlays (`5..8` planes, `4+4` color+alpha, and `4`-plane keyed wipes) and as a classifier signal (e.g., `16` identical `16`-entry RGB blocks identify `4+4` color+alpha).

#### `ANHD` (Animation Header, 40 bytes)
| Offset | Type | Field | Meaning |
| ---: | --- | --- | --- |
| 0 | `uint8` | `operation` | Delta codec: `0` (BODY), `5` (ANIM-5), `7` (NewTek ANIM-7), `8` (NewTek ANIM-8) |
| 10 | `uint32` | `abstime` | Total duration in NTSC jiffies (`1/60` s), stored on frame 1 |
| 14 | `uint32` | `reltime` | Per-frame jiffy delay |
| 18 | `uint8` | `interleave` | Ring-buffer depth `N` (`0` defaults to `2`; Toaster uses `2, 4, 6, 8, 10`) |
| 20 | `uint32` | `bits` | Sub-mode selector for NewTek ANIM-7 (`0x00, 0x01, 0x10, 0x11, 0x40, 0x50`) |

#### `BODY` (Frame 0 Bitplanes)
Scanlines are stored **row-interleaved**: for each row `y = 0..h-1`, all `nPlanes` rows of `row_bytes` appear in order `plane 0 .. plane nPlanes-1`, followed by one extra `row_bytes` mask row if `BMHD.masking == 1`.

When `compression == 1`, each scanline plane is decoded with standard **ByteRun1**:
- `b <= 127`: copy `b + 1` literal bytes.
- `b > 128`: repeat the next byte `257 - b` times.
- `b == 128`: no-op.

Bit `p` of pixel `(x, y)` lives in `planes[p][y * row_bytes + (x >> 3)]` at mask `0x80 >> (x & 7)` (MSB-first).

#### `FORM CrUD` / `TAGS` (NewTek Crouton Metadata)
Trailing `FORM CrUD` contains a `TAGS` chunk of big-endian `(tag_id: uint32, value: uint32)` pairs terminated by `tag_id == 0`:
- If `tag_id & 0x80000000 != 0`: scalar value in `value`; tag number is `tag_id & 0xFFFF`:
  - `0x0011` (`TagLoopAnims`): `1` marks a **looping live-video filter** (e.g., snowfall, starfield, VHS dropouts, glitch skew/roll) rather than a one-shot A→B transition.
  - `0x0038` / `0x0039` (`TagLatchAM` / `TagLatchBM`): `1` indicates that column `x == 0` holds an off-screen hardware video-latch control strip (used by `dropouts`).
  - `0x0041` (`TagInterlaced`): `1` marks a 480/482-line **interlaced frame** animation (2 NTSC fields per frame = 30 fps native).
  - `0x0055` (`TagFCountMode`): default Switcher speed preset selector.
  - `0x0057` / `0x0058` / `0x0059` (`TagSlowFCount`, `TagMedFCount`, `TagFastFCount`): NTSC 60 Hz **field-hold multipliers** per animation frame for Slow / Medium / Fast speeds (`0` locks that speed out).
- If `tag_id & 0x80000000 == 0`: inline variable-length payload of `word_align(value)` bytes follows.

---

### 2. Multi-Buffer Ring Interleave & `MakeFromPrev`

Standard Amiga ANIM uses double buffering (`interleave = 2`: frame `i` applies its delta to frame `i - 2`). NewTek Video Toaster 3.1/4000 animations routinely use **4, 6, 8, or 10 chip-RAM ring buffers** (matching `animatedeffects.a:BLDEF1`):

1. Read `N = raw_frames[1].anhd.interleave` (if `0`, `N = 2`).
2. Frame `0` decodes `BODY` into `ring[0]`.
3. For every subsequent delta frame `i >= 1`:
   - Target slot is `slot = i % N`.
   - **Startup rule (`MakeFromPrev`)**: if `1 <= i < N`, copy `ring[i - 1]` into `ring[slot]` **before** applying frame `i`'s `DLTA`.
   - For `i >= N`, apply frame `i`'s `DLTA` directly to `ring[slot]` (which holds frame `i - N`).

Ignoring `interleave > 2` or omitting `MakeFromPrev` causes progressive garbage/trails on multi-buffer effects (such as `organic smoke up`, `kikibell`, `gears up color !`, and `sphere in left`).

---

### 3. Delta Codecs

#### Method 5 (`op = 5`) — Standard Byte Vertical Delta
Starts with a 64-byte table of 16 big-endian `uint32` byte offsets (one per bitplane; `0` means plane unchanged). Each non-zero plane encodes `row_bytes` columns sequentially:
- Read `op_count` (`uint8`). If `0`, skip column.
- Start `row = 0`; repeat `op_count` times:
  - `op == 0`: RLE fill — read `count` (`uint8`) and `value` (`uint8`), write `value` vertically `count` rows.
  - `op & 0x80 != 0`: literal copy — read `op & 0x7F` bytes vertically.
  - `1..127`: vertical skip — `row += op`.

#### Method 7 (`op = 7`) — NewTek Proprietary ANIM-7
> **Key difference from standard IFF ANIM-7:** NewTek's Video Toaster Switcher does **not** use a 64-byte pointer table or separate opcode/data streams. All bitplanes are packed **sequentially** in a single `DLTA` stream, each plane terminated by a zero opcode (`0x00` for byte modes, `0x0000` for word/long modes).

`ANHD.bits` selects the unit size and write stride:

| `ANHD.bits` | Mode | Op Width | Unit Size | Skip Scale | Write Step |
| --- | --- | --- | ---: | ---: | --- |
| `0x00` | `WH` (Word Horizontal) | `int16` | 2 bytes | `skip * 2` | `2` |
| `0x01` | `LH` (Long Horizontal) | `int16` | 4 bytes | `skip * 4` | `4` |
| `0x10` | `WV` (Word Vertical) | `int16` | 2 bytes | `skip * 2` | `row_bytes` |
| `0x11` | `LV` (Long Vertical) | `int16` | 4 bytes | `skip * 4` | `row_bytes` |
| `0x40` | `BH` (Byte Horizontal) | `int8` | 1 byte | `skip * 1` | `1` |
| `0x50` | `BV` (Byte Vertical) | `int8` | 1 byte | `skip * 1` | `row_bytes` |

Per-plane loop starting at `pos = 0`:
1. Read signed `op` (`int8` for `0x40/0x50`, `int16` for `0x00/0x01/0x10/0x11`). If `op == 0`, finish this plane and continue directly to the next plane.
2. Read signed `skip` (`int16` BE) and advance `pos += skip * unit_size` (negative skips are valid and common in vertical modes!).
3. Dispatch on `op`:
   - `op > 0`: copy `op` literal units from stream, advancing `pos += step` after each unit.
   - `op == -1`: **pure skip** — read NO fill value (used for jumps larger than `±32767` units or repositioning).
   - `op < -1`: read 1 fill unit from stream and write it `-op` times (`(-op) & 0xFFFF` for 16-bit modes), advancing `pos += step` each time.

#### Method 8 (`op = 8`) — NewTek Reverse-Order Bulk Copy
Used for dense frames where delta encoding would exceed raw copy size (corresponding to the 68k `MOVEM.L` unrolled copy loop in `Switcher.main`):
1. **Header**: `12 * nPlanes` bytes — for each plane, three big-endian `uint32` fields `(word_offset, word_count, packed)`.
   - `high = packed >> 16`: number of 52-byte (`13 × uint32`) `MOVEM.L` blocks.
   - `low = packed & 0xFFFF`: remaining 16-bit words (`0..25`).
2. **Payload**: immediately after the `12 * nPlanes` header, for each plane with `word_count > 0`, start at `dst_end = (word_offset + word_count) * 2` and write **backwards**:
   - If `low & 1`: `dst_end -= 2`, copy 2 bytes.
   - Repeat `(low & ~1) // 2` times: `dst_end -= 4`, copy 4 bytes.
   - Repeat `high` times: `dst_end -= 52`, copy 52 bytes.

---

### 4. Hardware DVE Warp Maps (`768×241×3`)

Video Toaster 3D digital video effects (flying blocks, flying puzzle, color bars explode, spinning spheres, perspective flips, slats, tetris out, VHS skew/roll) are stored as **3-bitplane hardware coordinate maps** rather than alpha mattes.

#### Detection
A frame-0 check identifies every Hardware DVE with zero false positives:
- `width == 768`, `height == 241`, `num_planes == 3`, **and**
- `planes[2][0:4] == 0x15 0x2D 0x06 0x83` (Amiga `SPRITE1CTRL241` hardware sprite control header).

#### Encoding
- **Active NTSC window**: bitplane rows `1..240` (`240` scanlines), horizontal 4-pixel cells `3..182` (`180` cells × 4 px = `720` px).
- **Plane 2 (Vertical source row `srcY`)**: after the 4-byte `0x152D0683` header, each scanline `r = 0..240` has a 4-byte big-endian pair `(wa, wb)`:
  ```text
  srcY[r - 1] = ((wb >> 12) << 4) | (wa >> 12)    # 0..255 (active 0..239)
  ```
- **Plane 0 + Plane 1 (Horizontal `xCode`)**: on each active row `r = 1..240`, each byte holds two 4-bit nibbles (high nibble = even cell, low nibble = odd cell):
  ```text
  xCode = (nibble_plane1 << 4) | nibble_plane0    # 0..255
  ```

#### `xCode` Semantics
| `xCode` Range | Meaning | Rendering Rule |
| --- | --- | --- |
| `0` | Background | Show background video (`from` for `DVEIn`, `to` for `DVEOut`) |
| `1..7` | Drop shadow | Darken background by `(10 - xCode) / 10` (`1` subtle edge .. `7` 70% dark shadow) |
| `16..23` | Hardware SMPTE matte | Solid RGB from the Toaster's SMPTE EG 1-1990 color bar table (see below) |
| `64..255` | Warped foreground | Sample foreground at `u = clamp(250 - xCode, 0, 180) / 180`, `v = srcY[row] / 239` |

#### Hardware SMPTE Matte Table (`xCode 16..23`)
| Code | Color | RGB |
| ---: | --- | --- |
| `16` | 75% Blue | `(0, 0, 191)` |
| `17` | 75% Red | `(191, 0, 0)` |
| `18` | 75% Magenta | `(191, 0, 191)` |
| `19` | 75% Green | `(0, 191, 0)` |
| `20` | 75% Cyan | `(0, 191, 191)` |
| `21` | 75% Yellow | `(191, 191, 0)` |
| `22` | 75% White / Grey | `(191, 191, 191)` |
| `23` | Black matte | `(0, 0, 0)` |

#### Direction Detection
From the fraction of active foreground cells (`xCode >= 64`) on frame 0 (`c0`) vs. the last frame (`cL`):
- `c0 < 0.5` and `cL >= 0.5` → **`DVEIn`** (warps B over A).
- `c0 >= 0.5` and `cL < 0.5` → **`DVEOut`** (warps A over B).
- `c0 >= 0.5` and `cL >= 0.5` → **`DVEGlitch`**: if any frame has `max |srcY[r] - r| > 16` (vertical roll), cut A→B at the midpoint; otherwise (bottom flagging skew), smoothly crossfade A→B under the warp.

---

### 5. Rendering Mode Detection Order

Non-DVE multi-plane effects are classified in strict priority order:

1. **Static ILBM Gradient (`len(frames) == 1 && nPlanes > 1`)**: normalize pixel values to `[min_v .. max_v]` and sweep threshold across `steps` virtual frames.
2. **8-Plane 4+4 Color+Alpha (`nPlanes == 8`, 16 identical 16-entry CMAP blocks)**: `color = CMAP[v]`, `alpha = (v & 0x0F) * 17`; hard-cut A→B at the peak mean-alpha frame.
3. **5–8 Plane AGA Palette Color Overlay (`nPlanes >= 5`, full `CMAP`)**: `bg0` = dominant value on frame 0, `bgl` = dominant value on last frame. If `bgl != bg0`, `bgl` reveals B and all other values draw opaque `CMAP[v]`; otherwise swap A→B at peak coverage (hard cut if peak >= 90%, crossfade otherwise).
4. **3–4 Plane Special Modes (`nPlanes in {3, 4}`)**:
   - `bg0 == 0 && bgl == 1`: **Keyed Wipe** (`0` = A, `1` = B, `2..max` = opaque `CMAP[v]` if 4-plane with distinct colors, else translucent white glass highlight).
   - `bg0 == 0 && bgl == 0`: if peak mean brightness `>= 0.50`, **White Flash-Flare** (white overlay `v / max_val`, cut A→B at peak); else **Graphic/HUD Overlay** over crossfade.
5. **2-Plane Silhouette / Luma / Dropouts (`<= 4` distinct values)**:
   - If the dominant non-bg value covers `< 1/3` of the final frame → **2-Plane Overlay** (`DROPOUTS` when `CrUD.has_latch` is set: skip `x=0` latch strip, `v=1` opaque white, `v=2` opaque black; else `LUMA_OVERLAY` white `v / 3`).
   - Otherwise, if a third value exists alongside `bg` and `reveal` → **Silhouette Wipe** (`bg` = A, `reveal` = B, other = black silhouette).
6. **Soft / Hard Matte (default)**: scale `v / effective_max` where `effective_max` is the maximum value observed across all frames (handles sub-range mattes like `0..5` in 3 planes).

### 6. Timing & Frame Pacing Across ANIM / ILBM Types

Video Toaster animations are clocked to **NTSC 60 Hz video fields** (`1 jiffy = 1/60 s`). Unlike general-purpose Amiga ANIM files that vary `ANHD.reltime` per frame, Video Toaster transitions set `ANHD.reltime = 1` on every delta frame, store the total frame count in `ANHD.abstime` on frame 1, and encode speed presets in `FORM CrUD` (`animfxhandler.a:StuffNumAnimFrames`):

```text
total_fields = num_frames * fields_per_frame
duration_sec = total_fields / 60.0
```

In `CrUD.TAGS`, `TagSlowFCount` (`0x0057`), `TagMedFCount` (`0x0058`), and `TagFastFCount` (`0x0059`) specify how many 60 Hz NTSC fields each animation frame is held (`0` means that speed button is locked out on the Switcher).

#### How Each Effect Type Handles Timing

| Effect / ANIM Type | Typical Height | Stored Rate | Timing Metadata & Recommended Playback |
| --- | ---: | --- | --- |
| **Static `FORM ILBM` gradient** | `241` / `482` | n/a (1 frame) | No `ANHD`; decoder synthesizes `N` threshold steps (default `30` steps × `2` fields = **`1.0 s`** at 30 fps). |
| **Short field-rate wipes & DVEs** (`< 60` frames, e.g., 30–35 f wipes, `baseball !`, `block in`) | `240` / `241` | `1` field/frame at Fast, `2` at Med | Dividing `abstime` by `60` runs at Switcher **FAST** (`0.50 s`). Use **MEDIUM** (`fields_per_frame = 2`, 30 fps) for a natural **`1.0–1.2 s`** duration. |
| **Long field-rate ANIMs & DVEs** (`>= 60` frames, e.g., `kiki wave` 105 f, `kikibell` 139 f, `cbars explode` 157 f) | `240` / `241` | `1` field/frame (60 Hz) | Authored at 60 fields/sec (`TagFastFCount = 1`, often `TagMedFCount = 0`). Play at `fields_per_frame = 1` (`1.0–5.2 s`). |
| **Interlaced full-frame ANIMs** (`TagInterlaced = 1`, e.g., `superhero !` 40 f, `border flip in` 60 f) | `480` / `482` | `2` fields/frame (30 fps) | Each stored image is a full interlaced 30 fps frame (both odd & even fields). Enforce `fields_per_frame >= 2` so 40 frames plays in **`1.33 s`**, not `0.67 s`. |
| **Explicit slow-hold ANIMs** (`TagMedFCount > 2`, e.g., `organic burble 2` 30 f, `funky !` 12 f, `viewfinder` 6 f) | `241` / `480` / `482` | `6`, `15`, or `30` fields/frame | Must honor `TagMedFCount` (or `TagFastFCount > 1`): e.g., `viewfinder` (`6 f × 30 fields = 3.0 s`, giving a 1 Hz blinking `REC` indicator instead of a `0.10 s` flash). |
| **Looping live-video filters** (`TagLoopAnims = 1`, e.g., `dropouts`, `snowfall loop`, `glitch *`) | `240` / `241` / `482` | Continuous loop | Designed to loop indefinitely on a single live video bus until cancelled; exclude from one-shot A→B transition playlists or play once with crossfade. |

#### Reference Resolution Algorithm (`fields_per_frame`)

```python
if render_mode == RenderMode.GRADIENT:
    fields_per_frame = 2  # 30 steps @ 30 fps = 1.0s
else:
    base = total_jiffies or num_frames
    fpf = 1
    if crud_tags.med_fcount > 2:
        fpf = crud_tags.med_fcount
    elif crud_tags.fast_fcount > 1:
        fpf = crud_tags.fast_fcount
    if (crud_tags.is_interlaced or height >= 480) and fpf < 2:
        fpf = 2
    if fpf == 1 and base < 60:
        fpf = crud_tags.med_fcount if crud_tags.med_fcount >= 2 else 2
    duration_seconds = (base * fpf) / 60.0
```

> **Player tip (fixed-timestep game loops):** Large 6–8 bitplane AGA transitions can be 1–2 MB compressed and take 100–500 ms to decode on embedded devices (such as a Raspberry Pi). Always decode files **off the main render/update loop**, and cap per-draw tick catch-up so a brief stall cannot fast-forward past the opening frames of a transition.

---

## Reference Sample Suite (`samples/`)

All 22 samples are generated cleanly by `tools/generate_samples.py` and verified by `tests/test_reference_decoder.py`:

| File | Codec / Feature | Render Mode |
| --- | --- | --- |
| `01_ilbm_gradient.ilbm` | `FORM ILBM`, ByteRun1, sub-range `[2..13]` | Normalized gradient sweep |
| `02_ilbm_uncompressed_mask.ilbm` | `FORM ILBM`, `compression=0`, `masking=1` | Uncompressed + mask skip |
| `03_anim5_1bp_wipe.anim` | ANIM-5 (`op=5`), 1-plane | Hard matte wipe |
| `04_anim5_2bp_silhouette.anim` | ANIM-5 (`op=5`), 2-plane | Black silhouette wipe |
| `05_anim5_3bp_submax_matte.anim` | ANIM-5 (`op=5`), 3-plane max `5/7` | Sub-max matte normalization |
| `06_anim7_wh_0x00.anim` | ANIM-7 `0x00` WH (literal, RLE, `op=-1`, neg skip) | 1-plane matte wipe |
| `07_anim7_lh_0x01.anim` | ANIM-7 `0x01` LH | 1-plane matte wipe |
| `08_anim7_wv_0x10.anim` | ANIM-7 `0x10` WV | 2-plane silhouette wipe |
| `09_anim7_lv_0x11.anim` | ANIM-7 `0x11` LV | 2-plane silhouette wipe |
| `10_anim7_bh_0x40_4buf.anim` | ANIM-7 `0x40` BH + **4-buffer `MakeFromPrev`** | 4-plane soft matte |
| `11_anim7_bv_0x50.anim` | ANIM-7 `0x50` BV | 2-plane silhouette wipe |
| `12_anim8_bulk_6buf.anim` | ANIM-8 (`op=8`: 52B + longs + odd word) + **6-buffer** | 4-plane soft matte |
| `13_color_alpha_4plus4.anim` | Mixed ANIM-7 + ANIM-8, `16×16` CMAP blocks | 8-plane 4+4 color+alpha |
| `14_aga_color_overlay_6bp.anim` | ANIM-7 `0x11`, 6-plane full palette | AGA palette color overlay |
| `15a_keyed_glass_3bp.anim` | ANIM-7 `0x40`, 3-plane flat CMAP | Translucent glass keyed wipe |
| `15b_keyed_cmap_4bp.anim` | ANIM-7 `0x10`, 4-plane distinct CMAP | CMAP graphic keyed wipe |
| `16_flash_flare_4bp.anim` | ANIM-5, 4-plane peak white | Flash-flare cut |
| `17a_luma_snow_loop.anim` | ANIM-5, 2-plane + `CrUD` `TagLoopAnims=1` | Looping luma overlay |
| `17b_vhs_dropouts_latch.anim` | ANIM-5, 2-plane + `CrUD` `TagLatchAM/BM=1` | VHS dropouts (`x=0` latch skipped) |
| `18_dve_in_shadow_smpte.anim` | `768×241×3` Sprite 1 `0x152D0683` + ANIM-5 | `DVEIn` + drop shadow + SMPTE bars |
| `19a_dve_out.anim` | `768×241×3` Sprite 1 `0x152D0683` + ANIM-5 | `DVEOut` horizontal slats |
| `19b_dve_glitch_skew.anim` | `768×241×3` Sprite 1 + `CrUD` `TagLoopAnims=1` | `DVEGlitch` bottom flagging skew |

---

## Programmatic Usage (Pure Python)

```python
from toaster_anim import ToasterAnim, make_test_pattern_rgb, write_ppm

anim = ToasterAnim.from_file("samples/18_dve_in_shadow_smpte.anim")
print(anim.mode_summary, anim.num_frames, anim.duration_seconds)

w, h = 360, 240
src_a = make_test_pattern_rgb(w, h, "A")
src_b = make_test_pattern_rgb(w, h, "B")

for i in range(anim.num_frames):
    rgb = anim.blend_rgb(src_a, src_b, w, h, i)
    write_ppm(f"/tmp/frame_{i:03d}.ppm", rgb, w, h)
```

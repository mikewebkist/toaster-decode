"""
Reference Test Suite for Amiga Video Toaster ANIM / ILBM Decoders.

Runs with Python's standard library alone (`python3 -m unittest`) and under
`pytest` (`uv run pytest`). Verifies every codec variant, ring-buffer depth,
CrUD metadata tag, and rendering mode against the 22 clean-room fixtures in
samples/, and cross-checks pure-Python toaster_anim.py against the optional
NumPy wrapper toaster_transition.py when NumPy is installed.
"""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parent.parent
SAMPLES_DIR = ROOT / "samples"
sys.path.insert(0, str(ROOT))

from toaster_anim import (  # noqa: E402
    DVEMode,
    RenderMode,
    ToasterAnim,
    is_looping_file,
)


def solid_rgb(w: int, h: int, color: tuple[int, int, int]) -> bytes:
    return bytes(color) * (w * h)


def rgb_at(buf: bytes | bytearray, w: int, x: int, y: int) -> tuple[int, int, int]:
    p = (y * w + x) * 3
    return (buf[p], buf[p + 1], buf[p + 2])


class TestReferenceSamples(unittest.TestCase):
    COLOR_A = (10, 30, 200)
    COLOR_B = (20, 200, 40)

    def _load(self, name: str) -> ToasterAnim:
        path = SAMPLES_DIR / name
        self.assertTrue(path.is_file(), f"Missing sample fixture: {path}")
        return ToasterAnim.from_file(path)

    def test_all_22_samples_present_and_decode(self) -> None:
        files = sorted(p for p in SAMPLES_DIR.iterdir() if p.is_file() and not p.name.startswith("."))
        self.assertEqual(len(files), 22)
        for p in files:
            anim = ToasterAnim.from_file(p)
            self.assertGreater(anim.num_frames, 0, p.name)
            self.assertGreater(anim.width, 0, p.name)
            self.assertGreater(anim.height, 0, p.name)

    def test_01_ilbm_gradient_normalized(self) -> None:
        anim = self._load("01_ilbm_gradient.ilbm")
        self.assertEqual(anim.render_mode, RenderMode.GRADIENT)
        self.assertEqual((anim.width, anim.height, anim.num_planes), (64, 48, 4))
        f0 = anim.frame(0)
        f1 = anim.frame(1)
        fl = anim.frame(anim.num_frames - 1)
        assert f0.alpha is not None and f1.alpha is not None and fl.alpha is not None
        self.assertEqual(sum(f0.alpha), 0)
        self.assertGreater(sum(f1.alpha), 0, "Normalized [2..13] gradient must reveal pixels on frame 1")
        self.assertEqual(min(fl.alpha), 255)

    def test_02_ilbm_uncompressed_mask(self) -> None:
        anim = self._load("02_ilbm_uncompressed_mask.ilbm")
        self.assertEqual(anim.render_mode, RenderMode.GRADIENT)
        # Center pixel has gradient value 0 (revealed first), corner has 15 (revealed last).
        fm = anim.frame(anim.num_frames // 2)
        assert fm.alpha is not None
        self.assertEqual(fm.alpha[24 * 64 + 32], 255)
        self.assertEqual(fm.alpha[0], 0)

    def test_03_anim5_1bp_wipe(self) -> None:
        anim = self._load("03_anim5_1bp_wipe.anim")
        self.assertEqual(anim.render_mode, RenderMode.MATTE)
        self.assertEqual(anim.ops_seen, {(5, 0)})
        a = solid_rgb(64, 48, self.COLOR_A)
        b = solid_rgb(64, 48, self.COLOR_B)
        self.assertEqual(rgb_at(anim.blend_rgb(a, b, 64, 48, 0), 64, 32, 24), self.COLOR_A)
        mid = anim.blend_rgb(a, b, 64, 48, 4)
        self.assertEqual(rgb_at(mid, 64, 4, 24), self.COLOR_B)
        self.assertEqual(rgb_at(mid, 64, 60, 24), self.COLOR_A)
        self.assertEqual(rgb_at(anim.blend_rgb(a, b, 64, 48, anim.num_frames - 1), 64, 32, 24), self.COLOR_B)

    def test_04_anim5_2bp_silhouette(self) -> None:
        anim = self._load("04_anim5_2bp_silhouette.anim")
        self.assertEqual(anim.render_mode, RenderMode.SILHOUETTE)
        fm = anim.frame(anim.num_frames // 2)
        assert fm.alpha is not None and fm.silhouette is not None
        self.assertGreater(sum(1 for v in fm.silhouette if v > 0), 200)
        a = solid_rgb(64, 48, self.COLOR_A)
        b = solid_rgb(64, 48, self.COLOR_B)
        mid_rgb = anim.blend_rgb(a, b, 64, 48, anim.num_frames // 2)
        # Black silhouette pixels must be (0, 0, 0)
        has_black = any(rgb_at(mid_rgb, 64, x, 24) == (0, 0, 0) for x in range(64))
        self.assertTrue(has_black)
        self.assertEqual(rgb_at(anim.blend_rgb(a, b, 64, 48, anim.num_frames - 1), 64, 32, 24), self.COLOR_B)

    def test_05_anim5_3bp_submax_matte(self) -> None:
        anim = self._load("05_anim5_3bp_submax_matte.anim")
        self.assertEqual(anim.render_mode, RenderMode.MATTE)
        fl = anim.frame(anim.num_frames - 1)
        assert fl.alpha is not None
        self.assertEqual(min(fl.alpha), 255, "Sub-max 5/7 matte must normalize to full 255 on final frame")

    def test_06_to_11_all_six_anim7_variants(self) -> None:
        expected = [
            ("06_anim7_wh_0x00.anim", 0x00, 2, RenderMode.MATTE),
            ("07_anim7_lh_0x01.anim", 0x01, 2, RenderMode.MATTE),
            ("08_anim7_wv_0x10.anim", 0x10, 2, RenderMode.SILHOUETTE),
            ("09_anim7_lv_0x11.anim", 0x11, 2, RenderMode.SILHOUETTE),
            ("10_anim7_bh_0x40_4buf.anim", 0x40, 4, RenderMode.MATTE),
            ("11_anim7_bv_0x50.anim", 0x50, 2, RenderMode.SILHOUETTE),
        ]
        a = solid_rgb(64, 48, self.COLOR_A)
        b = solid_rgb(64, 48, self.COLOR_B)
        for name, bits, nbuf, mode in expected:
            with self.subTest(sample=name):
                anim = self._load(name)
                self.assertEqual(anim.ops_seen, {(7, bits)})
                self.assertEqual(anim.num_buffers, nbuf)
                self.assertEqual(anim.render_mode, mode)
                self.assertEqual(rgb_at(anim.blend_rgb(a, b, 64, 48, 0), 64, 32, 24), self.COLOR_A)
                self.assertEqual(rgb_at(anim.blend_rgb(a, b, 64, 48, anim.num_frames - 1), 64, 32, 24), self.COLOR_B)

    def test_12_anim8_bulk_6buf(self) -> None:
        anim = self._load("12_anim8_bulk_6buf.anim")
        self.assertEqual(anim.ops_seen, {(8, 0)})
        self.assertEqual(anim.num_buffers, 6)
        self.assertEqual(anim.render_mode, RenderMode.MATTE)
        a = solid_rgb(96, 48, self.COLOR_A)
        b = solid_rgb(96, 48, self.COLOR_B)
        self.assertEqual(rgb_at(anim.blend_rgb(a, b, 96, 48, 0), 96, 48, 24), self.COLOR_A)
        self.assertEqual(rgb_at(anim.blend_rgb(a, b, 96, 48, anim.num_frames - 1), 96, 48, 24), self.COLOR_B)

    def test_13_color_alpha_4plus4(self) -> None:
        anim = self._load("13_color_alpha_4plus4.anim")
        self.assertEqual(anim.render_mode, RenderMode.COLOR_ALPHA_4PLUS4)
        self.assertEqual(anim.num_buffers, 4)
        self.assertIn((7, 0x10), anim.ops_seen)
        self.assertIn((8, 0), anim.ops_seen)
        a = solid_rgb(64, 48, self.COLOR_A)
        b = solid_rgb(64, 48, self.COLOR_B)
        self.assertEqual(rgb_at(anim.blend_rgb(a, b, 64, 48, 0), 64, 32, 24), self.COLOR_A)
        peak = rgb_at(anim.blend_rgb(a, b, 64, 48, 5), 64, 32, 24)
        self.assertGreaterEqual(min(peak), 240, f"Expected bright white peak flash, got {peak}")
        self.assertEqual(rgb_at(anim.blend_rgb(a, b, 64, 48, anim.num_frames - 1), 64, 32, 24), self.COLOR_B)

    def test_14_aga_color_overlay_6bp(self) -> None:
        anim = self._load("14_aga_color_overlay_6bp.anim")
        self.assertEqual(anim.render_mode, RenderMode.COLOR_OVERLAY)
        fm = anim.frame(anim.num_frames // 2)
        assert fm.overlay_rgba is not None
        opaque_ov = sum(1 for i in range(3, len(fm.overlay_rgba), 4) if fm.overlay_rgba[i] == 255)
        self.assertGreater(opaque_ov, 300)
        a = solid_rgb(64, 48, self.COLOR_A)
        b = solid_rgb(64, 48, self.COLOR_B)
        self.assertEqual(rgb_at(anim.blend_rgb(a, b, 64, 48, anim.num_frames - 1), 64, 32, 24), self.COLOR_B)

    def test_15_keyed_glass_and_cmap(self) -> None:
        glass = self._load("15a_keyed_glass_3bp.anim")
        self.assertEqual(glass.render_mode, RenderMode.KEYED_GLASS)
        cmap_fx = self._load("15b_keyed_cmap_4bp.anim")
        self.assertEqual(cmap_fx.render_mode, RenderMode.KEYED_CMAP)
        a = solid_rgb(64, 48, self.COLOR_A)
        b = solid_rgb(64, 48, self.COLOR_B)
        for anim in (glass, cmap_fx):
            self.assertEqual(rgb_at(anim.blend_rgb(a, b, 64, 48, 0), 64, 32, 24), self.COLOR_A)
            self.assertEqual(rgb_at(anim.blend_rgb(a, b, 64, 48, anim.num_frames - 1), 64, 32, 24), self.COLOR_B)

    def test_16_flash_flare(self) -> None:
        anim = self._load("16_flash_flare_4bp.anim")
        self.assertEqual(anim.render_mode, RenderMode.FLASH_FLARE)
        a = solid_rgb(64, 48, self.COLOR_A)
        b = solid_rgb(64, 48, self.COLOR_B)
        self.assertEqual(rgb_at(anim.blend_rgb(a, b, 64, 48, 0), 64, 32, 24), self.COLOR_A)
        self.assertEqual(rgb_at(anim.blend_rgb(a, b, 64, 48, 5), 64, 32, 24), (255, 255, 255))
        self.assertEqual(rgb_at(anim.blend_rgb(a, b, 64, 48, anim.num_frames - 1), 64, 32, 24), self.COLOR_B)

    def test_17_luma_snow_and_vhs_dropouts_latch(self) -> None:
        snow = self._load("17a_luma_snow_loop.anim")
        self.assertEqual(snow.render_mode, RenderMode.LUMA_OVERLAY)
        self.assertTrue(snow.is_looping)
        self.assertTrue(is_looping_file(SAMPLES_DIR / "17a_luma_snow_loop.anim"))

        dr = self._load("17b_vhs_dropouts_latch.anim")
        self.assertEqual(dr.render_mode, RenderMode.DROPOUTS)
        self.assertTrue(dr.is_looping)
        self.assertTrue(dr.crud_tags.has_latch)
        f5 = dr.frame(5)
        assert f5.overlay_rgba is not None
        # x=0 latch column must be completely transparent
        for y in range(dr.height):
            self.assertEqual(f5.overlay_rgba[(y * dr.width) * 4 + 3], 0)
        # Active area must contain both crisp white (v=1) and crisp black (v=2) pixels
        whites = sum(
            1 for i in range(0, len(f5.overlay_rgba), 4)
            if f5.overlay_rgba[i + 3] == 255 and f5.overlay_rgba[i] == 255
        )
        blacks = sum(
            1 for i in range(0, len(f5.overlay_rgba), 4)
            if f5.overlay_rgba[i + 3] == 255 and f5.overlay_rgba[i] == 0
        )
        self.assertGreater(whites, 50)
        self.assertGreater(blacks, 10)

    def test_18_and_19_hardware_dve_modes(self) -> None:
        w, h = 180, 120
        a = solid_rgb(w, h, self.COLOR_A)
        b = solid_rgb(w, h, self.COLOR_B)

        # DVE In + SMPTE bars (f2) + drop shadow (f6) + full B (last)
        dve_in = self._load("18_dve_in_shadow_smpte.anim")
        self.assertEqual(dve_in.render_mode, RenderMode.DVE)
        self.assertEqual(dve_in.dve_mode, DVEMode.IN)
        self.assertFalse(dve_in.is_looping)
        self.assertEqual(rgb_at(dve_in.blend_rgb(a, b, w, h, 0), w, 90, 60), self.COLOR_A)
        # Frame 2 yellow SMPTE bar (bar 1 of 7 -> x around 38, y=40)
        self.assertEqual(rgb_at(dve_in.blend_rgb(a, b, w, h, 2), w, 38, 40), (191, 191, 0))
        # Frame 6 has warped Video B at center AND darkened drop shadow to the lower-right
        mid_rgb = dve_in.blend_rgb(a, b, w, h, 6)
        self.assertEqual(rgb_at(mid_rgb, w, 90, 60), self.COLOR_B)
        # Verify at least one darkened shadow pixel of COLOR_A (keep = 3/10 -> (3, 9, 60))
        shadow_target = (self.COLOR_A[0] * 3 // 10, self.COLOR_A[1] * 3 // 10, self.COLOR_A[2] * 3 // 10)
        has_shadow = any(
            rgb_at(mid_rgb, w, x, y) == shadow_target
            for y in range(h) for x in range(w)
        )
        self.assertTrue(has_shadow, "Expected 70% dark drop-shadow pixel (xCode=7)")
        self.assertEqual(rgb_at(dve_in.blend_rgb(a, b, w, h, dve_in.num_frames - 1), w, 90, 60), self.COLOR_B)

        # DVE Out
        dve_out = self._load("19a_dve_out.anim")
        self.assertEqual(dve_out.render_mode, RenderMode.DVE)
        self.assertEqual(dve_out.dve_mode, DVEMode.OUT)
        self.assertEqual(rgb_at(dve_out.blend_rgb(a, b, w, h, 0), w, 90, 60), self.COLOR_A)
        self.assertEqual(rgb_at(dve_out.blend_rgb(a, b, w, h, dve_out.num_frames - 1), w, 90, 60), self.COLOR_B)

        # DVE Glitch (non-rolling crossfade + looping CrUD tag)
        dve_gl = self._load("19b_dve_glitch_skew.anim")
        self.assertEqual(dve_gl.render_mode, RenderMode.DVE)
        self.assertEqual(dve_gl.dve_mode, DVEMode.GLITCH)
        self.assertTrue(dve_gl.is_looping)
        self.assertEqual(rgb_at(dve_gl.blend_rgb(a, b, w, h, 0), w, 90, 60), self.COLOR_A)
        mid_px = rgb_at(dve_gl.blend_rgb(a, b, w, h, 5), w, 90, 60)
        self.assertTrue(80 < mid_px[1] < 140, f"Expected smooth crossfade at mid frame, got {mid_px}")
        self.assertEqual(rgb_at(dve_gl.blend_rgb(a, b, w, h, dve_gl.num_frames - 1), w, 90, 60), self.COLOR_B)

    def test_parity_with_numpy_toaster_transition(self) -> None:
        try:
            import numpy as np
            import toaster_transition as tt
        except ImportError:
            self.skipTest("NumPy / toaster_transition not installed")

        for p in sorted(SAMPLES_DIR.iterdir()):
            if not p.is_file() or p.name.startswith("."):
                continue
            with self.subTest(sample=p.name):
                pure = ToasterAnim.from_file(p)
                fast = tt.ToasterTransition(p)
                self.assertEqual(pure.num_frames, fast.num_frames)
                self.assertEqual(pure.width, fast.width)
                self.assertEqual(pure.height, fast.height)
                self.assertEqual(pure.is_looping, fast.is_looping)
                self.assertEqual(pure.has_dve, fast.has_dve)
                self.assertEqual(pure.fields_per_frame, fast.fields_per_frame)
                self.assertAlmostEqual(pure.duration_seconds, fast.duration_seconds, places=5)
                # Compare raw chunky/DVE bytes on first, mid, and last frames
                for idx in {0, pure.num_frames // 2, pure.num_frames - 1}:
                    if pure.has_dve:
                        np_xc = fast._dve_frames[idx][0].tobytes()
                        self.assertEqual(pure.raw_frame(idx), np_xc)
                    else:
                        np_raw = fast.get_frame_raw(idx).astype(np.uint8).tobytes()
                        self.assertEqual(pure.raw_frame(idx), np_raw)


if __name__ == "__main__":
    unittest.main()

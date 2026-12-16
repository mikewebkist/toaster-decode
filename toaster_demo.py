#!/usr/bin/env python3
"""
Video Toaster Transition Demo

Interactive viewer and contact-sheet generator for Amiga Video Toaster IFF
ANIM/ILBM transitions. Defaults to the included clean-room reference suite in
samples/, or can be pointed at any directory of authentic NewTek Video Toaster
effect files (flat or organized into subdirectories like wipes/, overlays/,
decorative_frames/).

Usage:
    uv run --extra demo python toaster_demo.py
    uv run --extra demo python toaster_demo.py /path/to/effects
    uv run --extra demo python toaster_demo.py photo1.jpg photo2.jpg /path/to/effects
    uv run --extra demo python toaster_demo.py --filter dve
    uv run --extra demo python toaster_demo.py --list
    uv run --extra demo python toaster_demo.py --sheets /tmp/sheets

Controls:
    LEFT/RIGHT  - previous / next transition (interrupts current)
    ENTER       - replay current transition
    SPACE / R   - random transition
    TAB         - cycle category (all / subdirs / kiki / loops)
    P           - pause / resume mid-transition
    A           - toggle auto-play
    +/-         - adjust speed multiplier
    I           - show/hide info HUD
    F           - toggle fullscreen
    Q/ESC       - quit
"""

import argparse
from collections import OrderedDict
import os
import random
import sys

import numpy as np
from PIL import Image as PILImage

from toaster_transition import ToasterTransition, blend_pil, is_looping_file

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

DEFAULT_SIZE = (720, 480)
FPS = 30
HOLD_TIME = 1.5
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
IGNORED_EXTS = {".i", ".txt", ".md", ".json", ".yaml", ".yml", ".py"}


def make_test_image_pil(size, variant):
    """Generate authentic broadcast-style test patterns (PIL RGB)."""
    w, h = size
    if variant == "A":
        arr = np.zeros((h, w, 3), dtype=np.uint8)
        bars = [
            (205, 205, 205),
            (215, 215, 30),
            (30, 215, 215),
            (30, 195, 30),
            (215, 30, 215),
            (215, 30, 30),
            (30, 30, 215),
        ]
        for i, c in enumerate(bars):
            x0 = i * w // len(bars)
            x1 = (i + 1) * w // len(bars) if i + 1 < len(bars) else w
            arr[: int(h * 0.72), x0:x1] = c
        # Lower pluge/reference band
        arr[int(h * 0.72) :, :] = (28, 32, 42)
        arr[int(h * 0.78) : int(h * 0.94), w // 8 : w * 3 // 8] = (235, 235, 235)
        arr[int(h * 0.78) : int(h * 0.94), w * 5 // 8 : w * 7 // 8] = (18, 18, 18)
        return PILImage.fromarray(arr, mode="RGB")

    yy, xx = np.mgrid[0:h, 0:w]
    chk = ((xx // 40) + (yy // 40)) % 2
    c1 = np.array([25, 110, 195], dtype=np.uint8)
    c2 = np.array([15, 55, 110], dtype=np.uint8)
    arr = np.where(chk[:, :, None], c1, c2)
    # Subtle warm diagonal accent band so horizontal/vertical wipes stand out clearly
    diag = np.abs((xx / w) - (yy / h)) < 0.06
    arr = np.where(diag[:, :, None], np.array([210, 110, 35], dtype=np.uint8), arr)
    return PILImage.fromarray(arr, mode="RGB")


def make_test_image_surface(pygame, size, variant, label):
    """Create a pygame Surface from a broadcast test pattern with centered label."""
    pil_img = make_test_image_pil(size, variant)
    surf = pygame.image.fromstring(pil_img.tobytes(), size, "RGB")
    font = pygame.font.SysFont("monospace", 44, bold=True)
    text = font.render(label, True, (255, 255, 255))
    shadow = font.render(label, True, (0, 0, 0))
    tx = (size[0] - text.get_width()) // 2
    ty = (size[1] - text.get_height()) // 2
    surf.blit(shadow, (tx + 2, ty + 2))
    surf.blit(text, (tx, ty))
    return surf


def load_image_surface(pygame, path, size):
    """Load an image file, scale with cover-crop, and return a pygame Surface."""
    pil_img = PILImage.open(path).convert("RGB")
    tw, th = size
    iw, ih = pil_img.size
    scale = max(tw / iw, th / ih)
    new_w, new_h = int(iw * scale), int(ih * scale)
    pil_img = pil_img.resize((new_w, new_h), PILImage.LANCZOS)
    left = (new_w - tw) // 2
    top = (new_h - th) // 2
    pil_img = pil_img.crop((left, top, left + tw, top + th))
    return pygame.image.fromstring(pil_img.tobytes(), size, "RGB")


class EffectLibrary:
    """Lazy-loading, category-aware library with bounded LRU cache."""

    def __init__(self, roots, cache_size=8):
        self._entries = []  # list of (category, display_name, full_path)
        self._cache = OrderedDict()
        self._cache_size = cache_size
        self._failed = set()

        for category, directory in roots:
            if not os.path.isdir(directory):
                continue
            for name in sorted(os.listdir(directory)):
                path = os.path.join(directory, name)
                ext = os.path.splitext(name)[1].lower()
                if os.path.isdir(path) or name.startswith(".") or ext in IGNORED_EXTS:
                    continue
                display = f"{category}/{name}" if len(roots) > 1 else name
                looping = is_looping_file(path)
                self._entries.append((category, display, path, looping))

        self._active_indices = list(range(len(self._entries)))
        self.category = "all"
        self.filter_text = ""
        self.include_loops = False

    def set_filter(self, category="all", filter_text="", include_loops=False):
        self.category = category
        self.filter_text = filter_text
        self.include_loops = include_loops
        ft = filter_text.lower().strip()
        indices = []
        for idx, (cat, display, _path, looping) in enumerate(self._entries):
            if category == "loops":
                if not looping:
                    continue
            else:
                if looping and not include_loops and not ft:
                    continue
                if category == "kiki":
                    if "kiki" not in display.lower():
                        continue
                elif category != "all" and cat != category:
                    continue
            if ft and ft not in display.lower():
                continue
            indices.append(idx)
        self._active_indices = indices

    def __len__(self):
        return len(self._active_indices)

    @property
    def total_count(self):
        return len(self._entries)

    def list_active(self):
        return [(c, d, p) for c, d, p, _ in (self._entries[i] for i in self._active_indices)]

    def get_by_index(self, pos):
        if not self._active_indices:
            return None, None
        entry_idx = self._active_indices[pos % len(self._active_indices)]
        _, display, path, _ = self._entries[entry_idx]
        return self._load(display, path), display

    def get_random(self):
        if not self._active_indices:
            return None, None, 0
        for _ in range(min(20, len(self._active_indices))):
            pos = random.randrange(len(self._active_indices))
            tx, display = self.get_by_index(pos)
            if tx is not None:
                return tx, display, pos
        return None, None, 0

    def _load(self, display, path):
        if path in self._failed:
            return None
        if path in self._cache:
            self._cache.move_to_end(path)
            return self._cache[path]
        try:
            tx = ToasterTransition(path)
            if tx.num_frames > 0:
                self._cache[path] = tx
                while len(self._cache) > self._cache_size:
                    self._cache.popitem(last=False)
                return tx
        except Exception as exc:
            print(f"  Skipping {display}: {exc}")
        self._failed.add(path)
        return None


class TransitionState:
    """Manages an active transition including alpha, silhouette, and color overlays."""

    def __init__(self, pygame, effect, img_a, img_b, screen_size, speed_mult=1.0):
        self._pygame = pygame
        self.effect = effect
        self.screen_w, self.screen_h = screen_size
        dur = effect.duration_seconds if effect.duration_seconds > 0 else (effect.num_frames / FPS)
        self.total_ticks = max(1, int(round(dur * FPS / speed_mult)))
        self.tick = 0
        self.done = False

        self.arr_a = pygame.surfarray.pixels3d(img_a).copy().astype(np.float32)
        self.arr_b = pygame.surfarray.pixels3d(img_b).copy().astype(np.float32)
        if effect.has_dve:
            self._dve_a = np.transpose(self.arr_a.astype(np.uint8), (1, 0, 2)).copy()
            self._dve_b = np.transpose(self.arr_b.astype(np.uint8), (1, 0, 2)).copy()
        else:
            self._dve_a = None
            self._dve_b = None
        self._frame_cache = {}

    def _scale_mask(self, mask):
        img = PILImage.fromarray((mask * 255).astype(np.uint8), mode="L")
        img = img.resize((self.screen_w, self.screen_h), PILImage.BILINEAR)
        scaled = np.array(img, dtype=np.float32) / 255.0
        return scaled.T[:, :, np.newaxis]

    def _scale_overlay(self, overlay):
        img = PILImage.fromarray(overlay, mode="RGBA").resize(
            (self.screen_w, self.screen_h), PILImage.NEAREST
        )
        arr = np.array(img, dtype=np.float32)
        rgb = np.transpose(arr[:, :, :3], (1, 0, 2))
        alpha = (arr[:, :, 3].T / 255.0)[:, :, np.newaxis]
        return rgb, alpha

    def _get_scaled_layers(self, effect_frame):
        cached = self._frame_cache.get(effect_frame)
        if cached is not None:
            return cached

        alpha, silhouette, overlay = self.effect.get_frame_layers(effect_frame)
        alpha_s = self._scale_mask(alpha)
        sil_s = self._scale_mask(silhouette) if self.effect.has_silhouette else None
        ov_s = self._scale_overlay(overlay) if overlay is not None else None
        result = (alpha_s, sil_s, ov_s)
        self._frame_cache[effect_frame] = result
        return result

    def render_current(self, result_surface):
        t = min(1.0, self.tick / max(self.total_ticks - 1, 1))
        effect_frame = min(int(t * (self.effect.num_frames - 1)), self.effect.num_frames - 1)

        if self.effect.has_dve:
            warped = self.effect.apply_dve(self._dve_a, self._dve_b, effect_frame)
            self._pygame.surfarray.blit_array(result_surface, np.transpose(warped, (1, 0, 2)))
            return

        alpha, sil, ov = self._get_scaled_layers(effect_frame)
        blended = self.arr_a * (1.0 - alpha) + self.arr_b * alpha
        if sil is not None:
            blended = blended * (1.0 - sil)
        if ov is not None:
            ov_rgb, ov_a = ov
            blended = blended * (1.0 - ov_a) + ov_rgb * ov_a
        self._pygame.surfarray.blit_array(result_surface, blended.astype(np.uint8))

    def update(self, result_surface, paused=False):
        if self.done:
            return False
        self.render_current(result_surface)
        if not paused:
            if self.tick >= self.total_ticks - 1:
                self.done = True
            else:
                self.tick += 1
        return True


def render_sheets(library, out_dir):
    """Headless batch mode: write 4x3 contact sheets for every active transition."""
    os.makedirs(out_dir, exist_ok=True)
    tw, th = 192, 128
    img_a = make_test_image_pil((tw, th), "A")
    img_b = make_test_image_pil((tw, th), "B")

    ok = 0
    for idx, (_cat, display, _path) in enumerate(library.list_active()):
        tx, _ = library.get_by_index(idx)
        if tx is None:
            continue
        n = tx.num_frames
        frame_idxs = [int(i * (n - 1) / 11) for i in range(12)] if n >= 12 else list(range(n))
        sheet = PILImage.new("RGB", (4 * tw, 3 * th), (24, 24, 24))
        for k, fi in enumerate(frame_idxs):
            comp = blend_pil(img_a, img_b, tx, fi)
            sheet.paste(comp, ((k % 4) * tw, (k // 4) * th))
        safe = display.replace("/", "__").replace(" ", "_").replace("!", "excl")
        out_path = os.path.join(out_dir, f"{safe}.png")
        sheet.save(out_path)
        print(f"  [{idx + 1}/{len(library)}] {display}: {tx.mode_summary} ({n}f) -> {out_path}")
        ok += 1
    print(f"Rendered {ok}/{len(library)} contact sheets to {out_dir}")


def build_roots(custom_dir=None):
    """Discover effect directories.

    - With custom_dir: scans subdirectories as categories if present, plus any
      direct effect files in custom_dir.
    - Without custom_dir: defaults to the built-in clean-room samples/ suite.
    """
    if custom_dir:
        base = os.path.abspath(custom_dir)
        roots = []
        direct_files = False
        for name in sorted(os.listdir(base)):
            p = os.path.join(base, name)
            if name.startswith("."):
                continue
            if os.path.isdir(p):
                roots.append((name, p))
            elif os.path.splitext(name)[1].lower() not in IGNORED_EXTS:
                direct_files = True
        if direct_files or not roots:
            roots.insert(0, (os.path.basename(base), base))
        return roots

    samples_dir = os.path.join(BASE_DIR, "samples")
    if os.path.isdir(samples_dir):
        return [("samples", samples_dir)]
    return []


def build_categories(roots):
    cats = ["all"]
    if len(roots) > 1:
        for name, _ in roots:
            if name not in cats:
                cats.append(name)
    cats.extend(["kiki", "loops"])
    return cats


def parse_args(argv):
    parser = argparse.ArgumentParser(description="Video Toaster Transition Demo")
    parser.add_argument("positional", nargs="*", help="[image1] [image2] [effects_dir]")
    parser.add_argument("--category", default="all",
                        help="Transition category to show (default: all)")
    parser.add_argument("--filter", default="", dest="filter_text",
                        help="Case-insensitive substring filter on transition names")
    parser.add_argument("--list", action="store_true",
                        help="List matching transitions and exit")
    parser.add_argument("--include-loops", action="store_true",
                        help="Include looping live-video filters when scanning NewTek directories")
    parser.add_argument("--sheets", metavar="DIR",
                        help="Headless mode: render 4x3 contact sheets to DIR and exit")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(sys.argv[1:] if argv is None else argv)

    images = []
    custom_dir = None
    for arg in args.positional:
        if os.path.isdir(arg):
            custom_dir = arg
        elif os.path.isfile(arg):
            images.append(arg)

    roots = build_roots(custom_dir)
    categories = build_categories(roots)
    # Include all 22 reference samples (including looping examples) when running on samples/.
    include_loops = args.include_loops or (custom_dir is None)

    library = EffectLibrary(roots)
    library.set_filter(
        category=args.category,
        filter_text=args.filter_text,
        include_loops=include_loops,
    )

    if len(library) == 0:
        print(f"No matching effects found (category={args.category!r}, filter={args.filter_text!r}).")
        sys.exit(1)

    if args.list:
        for idx, (_cat, display, _path) in enumerate(library.list_active()):
            print(f"{idx + 1:3d}. {display}")
        print(f"Total: {len(library)} transitions")
        return

    if args.sheets:
        render_sheets(library, args.sheets)
        return

    import pygame

    pygame.init()
    screen_size = DEFAULT_SIZE
    fullscreen = False
    screen = pygame.display.set_mode(screen_size)
    pygame.display.set_caption("Video Toaster Transition Demo")

    print(f"Loaded {len(library)} transitions (category={library.category}, total={library.total_count})")

    if len(images) >= 2:
        img_a = load_image_surface(pygame, images[0], screen_size)
        img_b = load_image_surface(pygame, images[1], screen_size)
    elif len(images) == 1:
        img_a = load_image_surface(pygame, images[0], screen_size)
        img_b = make_test_image_surface(pygame, screen_size, "B", "IMAGE B")
    else:
        img_a = make_test_image_surface(pygame, screen_size, "A", "IMAGE A")
        img_b = make_test_image_surface(pygame, screen_size, "B", "IMAGE B")

    clock = pygame.time.Clock()
    speed_mult = 1.0
    effect_index = 0
    cat_index = categories.index(library.category) if library.category in categories else 0
    show_info = True
    paused = False
    auto_mode = not bool(args.filter_text)
    transition = None
    result_surface = pygame.Surface(screen_size)

    current_img = img_a
    other_img = img_b
    current_label = "A"
    hold_timer = 0.0
    active_effect_name = ""
    active_mode_summary = ""

    font = pygame.font.SysFont("monospace", 15)

    def start_effect(mode="current"):
        nonlocal transition, effect_index, active_effect_name, active_mode_summary, paused
        if len(library) == 0:
            return
        if mode == "random":
            tx, name, pos = library.get_random()
            effect_index = pos
        elif mode == "next":
            effect_index = (effect_index + 1) % len(library)
            tx, name = library.get_by_index(effect_index)
        elif mode == "prev":
            effect_index = (effect_index - 1) % len(library)
            tx, name = library.get_by_index(effect_index)
        else:
            tx, name = library.get_by_index(effect_index)

        if tx is not None:
            active_effect_name = name
            active_mode_summary = tx.mode_summary
            paused = False
            transition = TransitionState(
                pygame, tx, current_img, other_img, screen_size, speed_mult
            )

    # Immediately launch the first transition so the user sees action right away.
    start_effect("current")

    running = True
    while running:
        dt = clock.tick(FPS) / 1000.0

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_q, pygame.K_ESCAPE):
                    running = False
                elif event.key == pygame.K_f:
                    fullscreen = not fullscreen
                    screen = pygame.display.set_mode(
                        screen_size, pygame.FULLSCREEN if fullscreen else 0
                    )
                elif event.key == pygame.K_i:
                    show_info = not show_info
                elif event.key == pygame.K_p:
                    paused = not paused
                elif event.key in (pygame.K_SPACE, pygame.K_r):
                    start_effect("random")
                    if event.key == pygame.K_SPACE:
                        auto_mode = False
                elif event.key == pygame.K_RIGHT:
                    auto_mode = False
                    start_effect("next")
                elif event.key == pygame.K_LEFT:
                    auto_mode = False
                    start_effect("prev")
                elif event.key in (pygame.K_RETURN, pygame.K_BACKSPACE):
                    start_effect("current")
                elif event.key == pygame.K_TAB:
                    for _ in range(len(categories)):
                        cat_index = (cat_index + 1) % len(categories)
                        library.set_filter(categories[cat_index], args.filter_text, include_loops)
                        if len(library) > 0:
                            break
                    effect_index = 0
                    start_effect("current")
                elif event.key in (pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS):
                    speed_mult = min(4.0, speed_mult * 1.25)
                elif event.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                    speed_mult = max(0.25, speed_mult / 1.25)
                elif event.key == pygame.K_a:
                    auto_mode = not auto_mode
                    hold_timer = 0.0

        if auto_mode and (transition is None or transition.done):
            hold_timer += dt
            if hold_timer >= HOLD_TIME:
                start_effect("next")
                hold_timer = 0.0

        if transition is not None and not transition.done:
            transition.update(result_surface, paused=paused)
            screen.blit(result_surface, (0, 0))
        else:
            if transition is not None and transition.done:
                current_img, other_img = other_img, current_img
                current_label = "B" if current_label == "A" else "A"
                transition = None
                hold_timer = 0.0
            screen.blit(current_img, (0, 0))

        if show_info:
            lines = []
            if transition is not None and not transition.done:
                pct = int(transition.tick / max(transition.total_ticks - 1, 1) * 100)
                state = " [PAUSED]" if paused else ""
                lines.append(
                    f"[{effect_index + 1}/{len(library)}] {active_effect_name}  {pct}%{state}"
                )
                lines.append(active_mode_summary)
            else:
                lines.append(
                    f"Showing: Image {current_label}  |  Last: {active_effect_name}"
                )
                if active_mode_summary:
                    lines.append(active_mode_summary)
            lines.append(
                f"Cat: {library.category} ({len(library)})  |  Speed: {speed_mult:.2f}x  |  Auto: {'ON' if auto_mode else 'OFF'}"
            )
            lines.append(
                "[LEFT/RIGHT] step  [ENTER] replay  [SPACE] random  [TAB] category  [P] pause  [A] auto"
            )

            y = 8
            for line in lines:
                shadow = font.render(line, True, (0, 0, 0))
                text = font.render(line, True, (255, 255, 200))
                screen.blit(shadow, (11, y + 1))
                screen.blit(text, (10, y))
                y += 19

        pygame.display.flip()

    pygame.quit()


if __name__ == "__main__":
    main()

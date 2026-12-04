#!/usr/bin/env python3
"""
Studio-grade 60fps Motion Graphics Promo Video Renderer for foodmap.lol
Renders crisp PyCairo + PangoCairo vector frames (Inter + JetBrains Mono +
Noto Color Emoji + Natural Earth 110m 3D globe) piped directly into ffmpeg
with a frame-synchronized synthesized ambient/tactile stereo soundtrack.

Outputs:
  promo/foodmap-promo-16x9.mp4   (1920x1080 @ 60fps — X / Reddit / YouTube / HN)
  promo/foodmap-promo-9x16.mp4   (1080x1920 @ 60fps — TikTok / Reels / Shorts)
"""

from __future__ import annotations

import argparse
import math
import struct
import subprocess
import wave
from pathlib import Path

import cairo
import gi
gi.require_version("Pango", "1.0")
gi.require_version("PangoCairo", "1.0")
from gi.repository import Pango, PangoCairo

from render_og_card import load_globe_geometry, latlon_xyz, rounded_rect, draw_globe_logo

ROOT = Path(__file__).resolve().parent.parent
PROMO_DIR = ROOT / "promo"

FPS = 60
DURATION = 22.0
TOTAL_FRAMES = int(FPS * DURATION)


# --- Easing primitives ---
def clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return lo if x < lo else (hi if x > hi else x)


def smoothstep(t: float) -> float:
    t = clamp(t)
    return t * t * (3.0 - 2.0 * t)


def ease_out_expo(t: float) -> float:
    t = clamp(t)
    return 1.0 if t >= 1.0 else 1.0 - math.pow(2.0, -10.0 * t)


def ease_out_cubic(t: float) -> float:
    t = clamp(t)
    return 1.0 - (1.0 - t) ** 3


def ease_in_out_cubic(t: float) -> float:
    t = clamp(t)
    return 4 * t * t * t if t < 0.5 else 1 - ((-2 * t + 2) ** 3) / 2


def ease_out_back(t: float) -> float:
    t = clamp(t)
    c1 = 1.35
    c3 = c1 + 1.0
    return 1.0 + c3 * ((t - 1.0) ** 3) + c1 * ((t - 1.0) ** 2)


def prog(t: float, t0: float, t1: float) -> float:
    if t1 <= t0:
        return 1.0 if t >= t0 else 0.0
    return clamp((t - t0) / (t1 - t0))


# --- Text helper ---
def draw_text(
    ctx,
    x: float,
    y: float,
    text: str,
    font_desc: str,
    color=(1, 1, 1, 1),
    max_w: float | None = None,
    line_spacing: float = 1.12,
    align=Pango.Alignment.LEFT,
    markup: bool = False,
    center_x: bool = False,
):
    layout = PangoCairo.create_layout(ctx)
    layout.set_font_description(Pango.FontDescription(font_desc))
    layout.set_alignment(align)
    if max_w is not None:
        layout.set_width(int(max_w * Pango.SCALE))
        layout.set_wrap(Pango.WrapMode.WORD_CHAR)
    if line_spacing is not None:
        layout.set_line_spacing(line_spacing)
    if markup:
        layout.set_markup(text)
    else:
        layout.set_text(text)
    _, logical = layout.get_pixel_extents()
    dx = x - logical.width / 2.0 if center_x else x
    ctx.save()
    ctx.set_source_rgba(*color)
    ctx.move_to(dx, y)
    PangoCairo.show_layout(ctx, layout)
    ctx.restore()
    return logical.width, logical.height


# --- Synthesized Studio Soundtrack (48kHz stereo WAV) ---
def synthesize_soundtrack(wav_path: Path) -> None:
    sr = 48000
    n_samples = int(sr * DURATION)
    left = [0.0] * n_samples
    right = [0.0] * n_samples

    # 1. Warm Obsidian Ambient Sub-Pad (C2 = 65.41Hz, G2 = 98.0Hz, D3 = 146.83Hz)
    # Subtle volume envelope with fade-in and gentle outro resolve
    pad_freqs = [(65.406, 0.14), (97.999, 0.08), (130.813, 0.045), (195.998, 0.025)]
    for i in range(n_samples):
        t = i / sr
        env = min(1.0, t / 1.2) * min(1.0, max(0.0, (DURATION - t) / 1.6))
        # Gentle rhythmic breathing LFO
        lfo = 0.78 + 0.22 * math.sin(math.tau * 0.5 * t)
        val_l = 0.0
        val_r = 0.0
        for idx, (f, amp) in enumerate(pad_freqs):
            det = 0.18 if idx % 2 else -0.18
            val_l += amp * math.sin(math.tau * (f + det * 0.5) * t)
            val_r += amp * math.sin(math.tau * (f - det * 0.5) * t)
        # Subtle chord lift on outro (18.4s+)
        if t >= 18.4:
            ot = t - 18.4
            oenv = min(1.0, ot / 0.35) * math.exp(-ot * 0.45)
            chord = 0.07 * math.sin(math.tau * 261.63 * t) + 0.06 * math.sin(math.tau * 329.63 * t) + 0.05 * math.sin(math.tau * 392.00 * t)
            val_l += chord * oenv
            val_r += chord * oenv
        left[i] += val_l * env * lfo
        right[i] += val_r * env * lfo

    def add_chime(t_start: float, freq: float, amp: float = 0.22, dur: float = 0.55, pan: float = 0.0):
        s0 = int(t_start * sr)
        cnt = int(dur * sr)
        gl = math.sqrt(0.5 * (1.0 - pan))
        gr = math.sqrt(0.5 * (1.0 + pan))
        for k in range(cnt):
            idx = s0 + k
            if idx >= n_samples:
                break
            dt = k / sr
            env = min(1.0, dt / 0.004) * math.exp(-dt * 6.5)
            sig = (
                0.70 * math.sin(math.tau * freq * dt)
                + 0.22 * math.sin(math.tau * freq * 2.0 * dt) * math.exp(-dt * 12.0)
                + 0.08 * math.sin(math.tau * freq * 3.0 * dt) * math.exp(-dt * 20.0)
            )
            v = sig * env * amp
            left[idx] += v * gl
            right[idx] += v * gr

    def add_tick(t_start: float, freq: float = 1650.0, amp: float = 0.12, pan: float = 0.0):
        s0 = int(t_start * sr)
        cnt = int(0.035 * sr)
        gl = math.sqrt(0.5 * (1.0 - pan))
        gr = math.sqrt(0.5 * (1.0 + pan))
        for k in range(cnt):
            idx = s0 + k
            if idx >= n_samples:
                break
            dt = k / sr
            env = math.exp(-dt * 130.0)
            v = math.sin(math.tau * freq * dt) * env * amp
            left[idx] += v * gl
            right[idx] += v * gr

    def add_whoosh(t_center: float, dur: float = 0.55, amp: float = 0.11):
        s0 = int((t_center - dur * 0.5) * sr)
        cnt = int(dur * sr)
        # Smooth swept resonant sine + soft sub-thump
        for k in range(cnt):
            idx = s0 + k
            if idx < 0 or idx >= n_samples:
                continue
            u = k / cnt
            env = math.sin(u * math.pi) ** 2
            f = 90.0 + 340.0 * (u ** 1.4)
            v = math.sin(math.tau * f * (k / sr)) * env * amp
            left[idx] += v
            right[idx] += v

    # 2. Subtle Swiss precision 120bpm pulse ticks during active demos
    t_beat = 0.5
    beat_i = 0
    while t_beat < 18.2:
        accent = 0.075 if (beat_i % 4 == 0) else 0.038
        freq = 1480.0 if (beat_i % 4 == 0) else 1980.0
        add_tick(t_beat, freq=freq, amp=accent, pan=(-0.18 if beat_i % 2 else 0.18))
        t_beat += 0.5
        beat_i += 1

    # 3. Choreographed keyframe accents
    # Scene 1 text snaps
    add_tick(0.15, 1200.0, 0.14)
    add_tick(0.65, 1400.0, 0.14)
    add_chime(1.10, 523.25, 0.24, 0.65)  # C5 on SAMOSA?
    add_whoosh(3.35, 0.55, 0.12)

    # Scene 2 flight arc landings (FI, DE, JP, PL)
    add_chime(4.35, 587.33, 0.22, 0.55, pan=-0.25)  # D5 -> Finland
    add_chime(5.85, 659.25, 0.22, 0.55, pan=-0.10)  # E5 -> Germany
    add_chime(7.35, 783.99, 0.23, 0.55, pan=0.25)   # G5 -> Japan
    add_chime(8.85, 880.00, 0.24, 0.65, pan=0.10)   # A5 -> Poland
    add_chime(10.25, 1046.5, 0.18, 0.60, pan=0.0)   # C6 -> 213 Countries fan

    # Scene 3 Flavor compass transition + pulls
    add_whoosh(11.40, 0.50, 0.12)
    add_chime(12.60, 659.25, 0.22, 0.55, pan=-0.15)  # Sarawak Laksa
    add_chime(14.00, 783.99, 0.22, 0.55, pan=0.15)   # Tom Yum Goong

    # Scene 4 Method timeline transition + sweeps
    add_whoosh(15.20, 0.50, 0.12)
    add_chime(16.15, 587.33, 0.20, 0.50, pan=-0.20)  # Chicken Karahi Keema
    add_chime(17.30, 880.00, 0.22, 0.55, pan=0.20)   # Spicy Chicken Bulgogi

    # Scene 5 Outro resolve
    add_whoosh(18.40, 0.55, 0.12)
    add_chime(18.55, 523.25, 0.22, 1.2, pan=-0.2)
    add_chime(18.62, 659.25, 0.20, 1.2, pan=0.0)
    add_chime(18.70, 783.99, 0.22, 1.4, pan=0.2)

    # Write 16-bit PCM WAV with soft limiter
    raw = bytearray(n_samples * 4)
    pack_into = struct.pack_into
    for i in range(n_samples):
        sl = int(max(-0.95, min(0.95, math.tanh(left[i]))) * 32767)
        sr_v = int(max(-0.95, min(0.95, math.tanh(right[i]))) * 32767)
        pack_into("<hh", raw, i * 4, sl, sr_v)

    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(raw)


# --- Animated 3D Globe Renderer ---
def draw_animated_globe(ctx, rings, borders, cx, cy, R, center_lat, center_lon, origin_ll, arc_specs, alpha=1.0):
    if alpha <= 0.01:
        return
    rot_lon = math.radians(center_lon)
    rot_lat = math.radians(center_lat)
    c_lon, s_lon = math.cos(rot_lon), math.sin(rot_lon)
    c_lat, s_lat = math.cos(rot_lat), math.sin(rot_lat)

    def proj(x, y, z):
        x1 = x * c_lon - z * s_lon
        z1 = x * s_lon + z * c_lon
        y2 = y * c_lat - z1 * s_lat
        z2 = y * s_lat + z1 * c_lat
        return cx + x1 * R, cy - y2 * R, z2

    ctx.save()
    # Atmospheric glow
    halo = cairo.RadialGradient(cx, cy, R * 0.84, cx, cy, R * 1.24)
    halo.add_color_stop_rgba(0.0, 0.16, 0.34, 0.72, 0.24 * alpha)
    halo.add_color_stop_rgba(0.55, 1.0, 0.23, 0.19, 0.09 * alpha)
    halo.add_color_stop_rgba(1.0, 0.035, 0.035, 0.043, 0.0)
    ctx.arc(cx, cy, R * 1.24, 0, math.tau)
    ctx.set_source(halo)
    ctx.fill()

    # Ocean sphere
    ctx.save()
    ctx.arc(cx, cy, R, 0, math.tau)
    ocean = cairo.RadialGradient(cx - R * 0.32, cy - R * 0.32, R * 0.06, cx, cy, R)
    ocean.add_color_stop_rgba(0.0, 0.105, 0.165, 0.28, alpha)
    ocean.add_color_stop_rgba(0.55, 0.055, 0.088, 0.155, alpha)
    ocean.add_color_stop_rgba(1.0, 0.028, 0.042, 0.075, alpha)
    ctx.set_source(ocean)
    ctx.fill_preserve()
    ctx.clip()

    # Graticule
    ctx.set_source_rgba(0.58, 0.64, 0.72, 0.10 * alpha)
    ctx.set_line_width(1.0)
    for lat in range(-60, 61, 30):
        pen = False
        for lon in range(-180, 181, 6):
            sx, sy, z = proj(*latlon_xyz(lat, lon))
            if z > 0:
                if not pen:
                    ctx.move_to(sx, sy); pen = True
                else:
                    ctx.line_to(sx, sy)
            else:
                pen = False
        ctx.stroke()
    for lon in range(-180, 180, 30):
        pen = False
        for lat in range(-85, 86, 6):
            sx, sy, z = proj(*latlon_xyz(lat, lon))
            if z > 0:
                if not pen:
                    ctx.move_to(sx, sy); pen = True
                else:
                    ctx.line_to(sx, sy)
            else:
                pen = False
        ctx.stroke()

    # Land polygons
    for ring in rings:
        pts = []
        vis = 0
        for j in range(0, len(ring), 3):
            sx, sy, z = proj(ring[j], ring[j + 1], ring[j + 2])
            pts.append((sx, sy, z))
            if z > -0.04:
                vis += 1
        if vis < 3:
            continue
        ctx.new_path()
        for k, (sx, sy, z) in enumerate(pts):
            if z < 0:
                dx, dy = sx - cx, sy - cy
                d = math.hypot(dx, dy) or 1.0
                sx, sy = cx + dx / d * R, cy + dy / d * R
            if k == 0:
                ctx.move_to(sx, sy)
            else:
                ctx.line_to(sx, sy)
        ctx.close_path()
        ctx.set_source_rgba(0.14, 0.195, 0.27, alpha)
        ctx.fill_preserve()
        ctx.set_source_rgba(0.62, 0.70, 0.80, 0.34 * alpha)
        ctx.set_line_width(0.95)
        ctx.stroke()

    # Country borders
    ctx.set_source_rgba(0.62, 0.70, 0.80, 0.16 * alpha)
    ctx.set_line_width(0.6)
    for b in borders:
        pen = False
        for j in range(0, len(b), 3):
            sx, sy, z = proj(b[j], b[j + 1], b[j + 2])
            if z > 0.02:
                if not pen:
                    ctx.move_to(sx, sy); pen = True
                else:
                    ctx.line_to(sx, sy)
            else:
                pen = False
        ctx.stroke()
    ctx.restore()

    # Rim stroke
    ctx.arc(cx, cy, R, 0, math.tau)
    ctx.set_source_rgba(0.58, 0.65, 0.76, 0.38 * alpha)
    ctx.set_line_width(1.5)
    ctx.stroke()

    # Animated flight arcs
    if origin_ll and arc_specs:
        ox, oy, oz = latlon_xyz(*origin_ll)
        opx, opy, opz = proj(ox, oy, oz)

        for spec in arc_specs:
            p_arc = spec["progress"]
            if p_arc <= 0.005:
                continue
            tx, ty, tz = latlon_xyz(spec["lat"], spec["lon"])
            tpx, tpy, tpz = proj(tx, ty, tz)
            steps = 44
            max_s = max(1, int(round(steps * p_arc)))
            is_hi = spec.get("highlight", False)
            a_scale = (1.0 if is_hi else 0.75) * alpha

            head_xy = None
            for lw, al in ((8.0 if is_hi else 5.0, 0.22 * a_scale), (3.0 if is_hi else 2.0, 0.95 * a_scale)):
                ctx.new_path()
                for s in range(max_s + 1):
                    u = s / steps
                    x = ox * (1 - u) + tx * u
                    y = oy * (1 - u) + ty * u
                    z = oz * (1 - u) + tz * u
                    d = math.hypot(x, y, z) or 1.0
                    lift = 1.0 + math.sin(u * math.pi) * spec.get("lift", 0.16)
                    sx, sy, _ = proj(x / d * lift, y / d * lift, z / d * lift)
                    if s == 0:
                        ctx.move_to(sx, sy)
                    else:
                        ctx.line_to(sx, sy)
                    if s == max_s:
                        head_xy = (sx, sy)
                ctx.set_source_rgba(1.0, 0.23, 0.19, al)
                ctx.set_line_width(lw)
                ctx.set_line_cap(cairo.LINE_CAP_ROUND)
                ctx.stroke()

            # Comet head while flying
            if head_xy and p_arc < 0.99:
                ctx.arc(head_xy[0], head_xy[1], 5.5, 0, math.tau)
                ctx.set_source_rgba(1, 1, 1, 0.95 * alpha)
                ctx.fill()

            # Landed pin + ripple
            if p_arc >= 0.98 and tpz > -0.05:
                land_age = spec.get("land_age", 1.0)
                if 0.0 <= land_age <= 0.7:
                    rr = 6.0 + land_age * 38.0
                    ra = (1.0 - land_age / 0.7) * 0.65 * alpha
                    ctx.arc(tpx, tpy, rr, 0, math.tau)
                    ctx.set_source_rgba(1.0, 0.23, 0.19, ra)
                    ctx.set_line_width(2.0)
                    ctx.stroke()
                ctx.arc(tpx, tpy, 6.0 if is_hi else 4.5, 0, math.tau)
                ctx.set_source_rgba(1, 1, 1, alpha)
                ctx.fill_preserve()
                ctx.set_source_rgba(1.0, 0.23, 0.19, alpha)
                ctx.set_line_width(2.2)
                ctx.stroke()

                # Tiny floating country code tag on globe
                if spec.get("code") and is_hi:
                    bx_tag = (tpx - 44) if spec["code"] == "DE" else (tpx + 10)
                    rounded_rect(ctx, bx_tag, tpy - 12, 34, 20, 2)
                    ctx.set_source_rgba(0.05, 0.05, 0.065, 0.90 * alpha)
                    ctx.fill_preserve()
                    ctx.set_source_rgba(1.0, 0.23, 0.19, 0.75 * alpha)
                    ctx.set_line_width(1.0)
                    ctx.stroke()
                    draw_text(ctx, bx_tag + 6, tpy - 9, spec["code"], "JetBrains Mono Bold 8.5", (1, 1, 1, alpha))

        # Origin beacon with subtle breathing pulse
        if opz > -0.05:
            pulse = 14.0 + 7.0 * (0.5 + 0.5 * math.sin(spec_time_global * 4.5))
            ctx.arc(opx, opy, pulse, 0, math.tau)
            ctx.set_source_rgba(1.0, 0.23, 0.19, 0.24 * alpha)
            ctx.fill()
            ctx.arc(opx, opy, 8.0, 0, math.tau)
            ctx.set_source_rgba(1.0, 0.23, 0.19, alpha)
            ctx.fill_preserve()
            ctx.set_source_rgba(1, 1, 1, alpha)
            ctx.set_line_width(2.5)
            ctx.stroke()
    ctx.restore()


spec_time_global = 0.0


def draw_chrome(ctx, W: int, H: int, vertical: bool, active_plane: str = "", header_dish: str = "", alpha: float = 1.0):
    # Obsidian background
    ctx.set_source_rgb(0.035, 0.035, 0.043)
    ctx.paint()

    # Subtle architectural grid
    ctx.set_source_rgba(1, 1, 1, 0.032)
    ctx.set_line_width(1.0)
    step = 64 if not vertical else 54
    for gx in range(step, W, step):
        ctx.move_to(gx + 0.5, 28); ctx.line_to(gx + 0.5, H - 28)
    for gy in range(step, H, step):
        ctx.move_to(28, gy + 0.5); ctx.line_to(W - 28, gy + 0.5)
    ctx.stroke()

    # Outer architectural hairline + signal corners
    pad = 28 if not vertical else 24
    ctx.rectangle(pad + 0.5, pad + 0.5, W - 2 * pad - 1, H - 2 * pad - 1)
    ctx.set_source_rgb(0.145, 0.145, 0.16)
    ctx.set_line_width(1.0)
    ctx.stroke()

    ctx.set_source_rgb(1.0, 0.23, 0.19)
    ctx.set_line_width(2.4)
    cl = 18
    for (x0, y0, dx, dy) in [
        (pad, pad, cl, cl), (W - pad, pad, -cl, cl),
        (pad, H - pad, cl, -cl), (W - pad, H - pad, -cl, -cl),
    ]:
        ctx.move_to(x0 + dx, y0); ctx.line_to(x0, y0); ctx.line_to(x0, y0 + dy)
        ctx.stroke()

    # Top sleek header bar when in product scenes
    if active_plane and alpha > 0.02:
        hy = pad + 20
        hx = pad + 26
        draw_globe_logo(ctx, hx, hy, 34)
        draw_text(ctx, hx + 44, hy + 4, "foodmap.lol", "Inter Bold 17", (1, 1, 1, alpha))
        if header_dish:
            draw_text(ctx, hx + 186, hy + 6, "/", "JetBrains Mono Regular 14", (0.35, 0.35, 0.40, alpha))
            draw_text(ctx, hx + 208, hy + 5, header_dish, "Inter SemiBold 15.5", (0.94, 0.94, 0.96, alpha))

        # Bottom segmented plane rail (matching real foodmap.lol!)
        tabs = [("globe", "GLOBE"), ("palate", "FLAVOR"), ("craft", "METHOD")]
        tw = 118 if not vertical else 132
        th = 42 if not vertical else 48
        total_w = tw * 3
        rx = (W - total_w) / 2.0
        ry = H - pad - th - 20
        rounded_rect(ctx, rx, ry, total_w, th, 2)
        ctx.set_source_rgba(0.05, 0.05, 0.065, 0.95 * alpha)
        ctx.fill_preserve()
        ctx.set_source_rgba(0.25, 0.25, 0.28, alpha)
        ctx.set_line_width(1.2)
        ctx.stroke()
        for idx, (pid, lbl) in enumerate(tabs):
            tx = rx + idx * tw
            is_act = pid == active_plane
            if is_act:
                ctx.rectangle(tx + 1, ry + 1, tw - 2, th - 2)
                ctx.set_source_rgba(1, 1, 1, alpha)
                ctx.fill()
            elif idx > 0:
                ctx.move_to(tx + 0.5, ry); ctx.line_to(tx + 0.5, ry + th)
                ctx.set_source_rgba(0.18, 0.18, 0.21, alpha)
                ctx.set_line_width(1.0)
                ctx.stroke()
            draw_text(
                ctx, tx + tw / 2.0, ry + (12 if not vertical else 15),
                lbl, "JetBrains Mono Bold 10.5",
                (0.035, 0.035, 0.043, alpha) if is_act else (0.62, 0.62, 0.66, alpha),
                center_x=True,
            )


def render_frame(ctx, W: int, H: int, vertical: bool, t: float, rings, borders):
    global spec_time_global
    spec_time_global = t

    # =======================================================================
    # SCENE 1: COLD-OPEN KINETIC HOOK (0.0s – 3.4s)
    # =======================================================================
    if t < 3.45:
        fade_out = 1.0 - smoothstep(prog(t, 2.95, 3.45))
        draw_chrome(ctx, W, H, vertical)

        # Subtle background radial crimson aura
        g = cairo.RadialGradient(W * 0.5, H * 0.48, 20, W * 0.5, H * 0.48, max(W, H) * 0.48)
        g.add_color_stop_rgba(0.0, 1.0, 0.23, 0.19, 0.13 * fade_out)
        g.add_color_stop_rgba(1.0, 0.035, 0.035, 0.043, 0.0)
        ctx.set_source(g)
        ctx.paint()

        # Subtle spinning wireframe hint behind hook
        if t > 1.8:
            ga = smoothstep(prog(t, 1.8, 3.0)) * 0.26 * fade_out
            draw_animated_globe(ctx, rings, borders, W * 0.5, H * 0.52, min(W, H) * 0.36, 26, 40 + t * 14, None, None, alpha=ga)

        p1 = ease_out_expo(prog(t, 0.12, 0.72))
        p2 = ease_out_expo(prog(t, 0.58, 1.15))
        p3 = ease_out_back(prog(t, 1.05, 1.65))
        p4 = ease_out_cubic(prog(t, 1.95, 2.55))

        cy = H * 0.34 if not vertical else H * 0.36
        sz1 = 44 if not vertical else 38
        sz_hero = 86 if not vertical else 68

        if p1 > 0.01:
            draw_text(
                ctx, W * 0.5, cy - 26 + (1 - p1) * 32,
                "WHAT IS FINLAND'S",
                f"JetBrains Mono Bold {int(sz1 * 0.52)}",
                (0.65, 0.65, 0.70, p1 * fade_out), center_x=True,
            )
        if p2 > 0.01:
            draw_text(
                ctx, W * 0.5, cy + 28 + (1 - p2) * 32,
                "VERSION OF A",
                f"Inter Bold {sz1}",
                (0.95, 0.95, 0.97, p2 * fade_out), center_x=True,
            )
        if p3 > 0.01:
            ctx.save()
            sc = 0.86 + 0.14 * p3
            ctx.translate(W * 0.5, cy + 150)
            ctx.scale(sc, sc)
            draw_text(
                ctx, 0, -48,
                '🇮🇳  SAMOSA<span foreground="#FF3B30">?</span>',
                f"Inter Bold {sz_hero}",
                (1, 1, 1, clamp(p3) * fade_out), center_x=True, markup=True,
            )
            # Signal red underline sweep
            uw = (540 if not vertical else 440) * ease_out_expo(prog(t, 1.30, 1.85))
            ctx.rectangle(-uw / 2.0, 74, uw, 5)
            ctx.set_source_rgba(1.0, 0.23, 0.19, fade_out)
            ctx.fill()
            ctx.restore()

        if p4 > 0.01:
            draw_text(
                ctx, W * 0.5, cy + (268 if not vertical else 260) + (1 - p4) * 18,
                "SPIN THE GLOBE TO FIND OUT",
                "JetBrains Mono SemiBold 15",
                (1.0, 0.36, 0.32, p4 * fade_out), center_x=True,
            )
        return

    # =======================================================================
    # SCENE 2: LIVE 3D GLOBE TRANSLATION CHOREOGRAPHY (3.45s – 11.45s)
    # =======================================================================
    if t < 11.45:
        lt = t - 3.45
        s_in = ease_out_cubic(prog(lt, 0.0, 0.45))
        s_out = 1.0 - smoothstep(prog(lt, 7.55, 8.0))
        al = s_in * s_out
        draw_chrome(ctx, W, H, vertical, active_plane="globe", header_dish="🇮🇳  Samosa", alpha=al)

        # Smooth camera pan across Eurasia as arcs launch
        # Starts centered near India (lon 76, lat 24), gently glides to lon 58, lat 35
        cam_p = ease_in_out_cubic(prog(lt, 0.2, 6.2))
        c_lon = 74.0 - cam_p * 16.0 + math.sin(lt * 0.6) * 2.5
        c_lat = 24.0 + cam_p * 11.0

        # Globe placement
        if not vertical:
            gx, gy, gR = W * 0.36, H * 0.51, 345.0 * (0.92 + 0.08 * s_in)
        else:
            gx, gy, gR = W * 0.50, H * 0.34, 340.0 * (0.92 + 0.08 * s_in)

        # 4 primary arcs + fan-out wave at lt > 6.6s
        primary_targets = [
            {"lat": 61.9, "lon": 25.7, "code": "FI", "flag": "🇫🇮", "country": "FINLAND", "dish": "Lihapiirakka", "sub": "Crispy fried savory hand pie · 94%", "t0": 0.45, "t1": 0.90},
            {"lat": 51.2, "lon": 10.4, "code": "DE", "flag": "🇩🇪", "country": "GERMANY", "dish": "Maultaschen", "sub": "Swabian stuffed dough pocket · 92%", "t0": 1.95, "t1": 2.40},
            {"lat": 36.2, "lon": 138.2, "code": "JP", "flag": "🇯🇵", "country": "JAPAN", "dish": "Japanese Pork Gyoza", "sub": "Crisp-seared savory dumpling · 91%", "t0": 3.45, "t1": 3.90},
            {"lat": 52.0, "lon": 19.1, "code": "PL", "flag": "🇵🇱", "country": "POLAND", "dish": "Polish Pierogi Ruskie", "sub": "Savory filled dough classic · 95%", "t0": 4.95, "t1": 5.40},
        ]
        arc_specs = []
        active_idx = -1
        for idx, pt in enumerate(primary_targets):
            p_a = ease_out_cubic(prog(lt, pt["t0"], pt["t1"]))
            if p_a > 0:
                active_idx = idx
            arc_specs.append({
                "lat": pt["lat"], "lon": pt["lon"], "code": pt["code"],
                "progress": p_a,
                "land_age": lt - pt["t1"] if lt >= pt["t1"] else -1.0,
                "highlight": True,
            })

        # Bonus fan-out wave at lt >= 6.4s showing global scale (213 countries!)
        if lt >= 6.3:
            fan_pts = [
                (55.4, -3.4), (39.0, 35.2), (41.9, 12.6), (48.4, 31.2),
                (35.8, 104.2), (61.5, 65.0), (26.8, 30.8), (15.9, 100.9),
            ]
            for j, (fla, flo) in enumerate(fan_pts):
                fp = ease_out_cubic(prog(lt, 6.35 + j * 0.06, 6.85 + j * 0.06))
                if fp > 0:
                    arc_specs.append({"lat": fla, "lon": flo, "progress": fp, "highlight": False, "lift": 0.13})

        draw_animated_globe(ctx, rings, borders, gx, gy, gR, c_lat, c_lon, (21.5, 78.5), arc_specs, alpha=al)

        # Right-hand (or bottom in vertical) architectural comparison tray!
        if not vertical:
            tx, ty, tw = W * 0.60, 154, 650
            card_h = 132
            card_gap = 16
        else:
            tx, ty, tw = 74, H * 0.56, W - 148
            card_h = 136
            card_gap = 16

        # Tray header eyebrow
        n_shown = sum(1 for pt in primary_targets if lt >= pt["t1"] - 0.05)
        cnt_display = 213 if lt >= 6.7 else n_shown
        if lt >= 6.45 and lt < 6.7:
            cnt_display = int(4 + ease_out_expo(prog(lt, 6.45, 6.7)) * 209)

        draw_text(
            ctx, tx, ty - 48,
            f'SIMILAR TO <span foreground="#FFFFFF">🇮🇳 SAMOSA</span>  ·  <span foreground="#FF3B30">{cnt_display} {"COUNTRIES" if cnt_display != 1 else "COUNTRY"}</span>',
            "JetBrains Mono Bold 13", (0.55, 0.55, 0.60, al), markup=True,
        )

        for idx, pt in enumerate(primary_targets):
            cp = ease_out_back(prog(lt, pt["t1"] - 0.05, pt["t1"] + 0.36))
            if cp <= 0.01:
                continue
            ca = clamp(cp) * al
            cy_i = ty + idx * (card_h + card_gap) + (1.0 - clamp(cp)) * 28
            is_newest = (idx == active_idx) and (lt < 6.4)

            rounded_rect(ctx, tx, cy_i, tw, card_h, 3)
            ctx.set_source_rgba(0.065, 0.065, 0.082, 0.94 * ca)
            ctx.fill_preserve()
            ctx.set_source_rgba(*( (1.0, 0.23, 0.19, 0.9 * ca) if is_newest else (0.18, 0.18, 0.21, ca) ))
            ctx.set_line_width(1.8 if is_newest else 1.0)
            ctx.stroke()

            # Signal left bar on newest card
            if is_newest:
                ctx.rectangle(tx, cy_i, 4, card_h)
                ctx.set_source_rgba(1.0, 0.23, 0.19, ca)
                ctx.fill()

            draw_text(ctx, tx + 22, cy_i + 18, f"{pt['flag']}  {pt['country']}", "JetBrains Mono Bold 11.5", (0.62, 0.62, 0.68, ca))
            draw_text(ctx, tx + 22, cy_i + 44, pt["dish"], "Inter Bold 24", (1, 1, 1, ca))
            draw_text(ctx, tx + 22, cy_i + 88, pt["sub"], "Inter Medium 13", (0.64, 0.64, 0.70, ca))

            # Kinship badge pill top right
            rounded_rect(ctx, tx + tw - 154, cy_i + 16, 134, 24, 2)
            ctx.set_source_rgba(1.0, 0.23, 0.19, 0.14 * ca)
            ctx.fill_preserve()
            ctx.set_source_rgba(1.0, 0.23, 0.19, 0.55 * ca)
            ctx.set_line_width(1.0)
            ctx.stroke()
            draw_text(ctx, tx + tw - 87, cy_i + 21, "CULINARY TWIN", "JetBrains Mono Bold 8.5", (1.0, 0.42, 0.38, ca), center_x=True)
        return

    # =======================================================================
    # SCENE 3: 6-AXIS FLAVOR COMPASS (11.45s – 15.25s)
    # =======================================================================
    if t < 15.25:
        lt = t - 11.45
        s_in = ease_out_cubic(prog(lt, 0.0, 0.40))
        s_out = 1.0 - smoothstep(prog(lt, 3.40, 3.80))
        al = s_in * s_out
        draw_chrome(ctx, W, H, vertical, active_plane="palate", header_dish="🇯🇵  Tonkotsu Ramen", alpha=al)

        # Polar compass center
        if not vertical:
            cx, cy, R = W * 0.38, H * 0.53, 270.0
            rx, ry, rw = W * 0.62, 230, 620
        else:
            cx, cy, R = W * 0.50, H * 0.39, 250.0
            rx, ry, rw = 74, H * 0.65, W - 148

        # 6 flavor axes matching real PALATE_SECTORS angles!
        sectors = [
            ("SPICY", -90), ("RICH", -30), ("SAVORY", 30),
            ("SWEET", 90), ("TANGY", 150), ("AROMATIC", -150),
        ]

        # Concentric architectural rings
        for ring_f in (0.33, 0.66, 1.0):
            ctx.new_path()
            ctx.arc(cx, cy, R * ring_f, 0, math.tau)
            ctx.set_source_rgba(0.28, 0.28, 0.33, (0.55 if ring_f == 1.0 else 0.30) * al)
            ctx.set_line_width(1.2 if ring_f == 1.0 else 0.9)
            ctx.stroke()

        for lbl, deg in sectors:
            rad = math.radians(deg)
            ex, ey = cx + math.cos(rad) * R, cy + math.sin(rad) * R
            ctx.new_path()
            ctx.move_to(cx, cy); ctx.line_to(ex, ey)
            ctx.set_source_rgba(0.26, 0.26, 0.30, 0.45 * al)
            ctx.set_line_width(1.0)
            ctx.stroke()
            lx = cx + math.cos(rad) * (R + 36)
            ly = cy + math.sin(rad) * (R + 30) - 9
            is_hi = (lbl == "SPICY" and lt < 2.2) or (lbl == "TANGY" and lt >= 2.2)
            draw_text(
                ctx, lx, ly, lbl, "JetBrains Mono Bold 12",
                (1.0, 0.28, 0.24, al) if is_hi else (0.58, 0.58, 0.64, al),
                center_x=True,
            )

        # Animated vector drag: center -> SPICY (-90°, r=0.82) -> TANGY (150°, r=0.82)
        if lt < 2.0:
            pull = ease_out_expo(prog(lt, 0.35, 1.15))
            ang = math.radians(-90.0)
            r_cur = 0.84 * pull
        else:
            sw = ease_in_out_cubic(prog(lt, 2.0, 2.65))
            ang = math.radians(-90.0 - 120.0 * sw)  # smoothly sweeps through AROMATIC to TANGY (+150° == -210°)
            r_cur = 0.84

        # Live flavor profile polygon (interpolates smoothly!)
        ramen_v = [0.16, 0.88, 0.90, 0.22, 0.18, 0.45]
        laksa_v = [0.86, 0.72, 0.78, 0.24, 0.54, 0.88]
        tomyum_v = [0.76, 0.24, 0.72, 0.20, 0.94, 0.90]
        if lt < 2.0:
            u = ease_out_expo(prog(lt, 0.35, 1.15))
            vals = [ramen_v[k] * (1 - u) + laksa_v[k] * u for k in range(6)]
        else:
            u = ease_in_out_cubic(prog(lt, 2.0, 2.65))
            vals = [laksa_v[k] * (1 - u) + tomyum_v[k] * u for k in range(6)]

        ctx.new_path()
        for k, (_, deg) in enumerate(sectors):
            rad = math.radians(deg)
            px = cx + math.cos(rad) * R * vals[k]
            py = cy + math.sin(rad) * R * vals[k]
            if k == 0:
                ctx.move_to(px, py)
            else:
                ctx.line_to(px, py)
        ctx.close_path()
        ctx.set_source_rgba(1.0, 0.23, 0.19, 0.18 * al)
        ctx.fill_preserve()
        ctx.set_source_rgba(1.0, 0.23, 0.19, 0.85 * al)
        ctx.set_line_width(2.0)
        ctx.stroke()

        # Vector pull line + draggable reticle
        vx = cx + math.cos(ang) * R * r_cur
        vy = cy + math.sin(ang) * R * r_cur
        ctx.move_to(cx, cy); ctx.line_to(vx, vy)
        ctx.set_source_rgba(1.0, 0.23, 0.19, 0.95 * al)
        ctx.set_line_width(3.0)
        ctx.stroke()

        ctx.arc(vx, vy, 12, 0, math.tau)
        ctx.set_source_rgba(1.0, 0.23, 0.19, 0.28 * al)
        ctx.fill()
        ctx.arc(vx, vy, 6.5, 0, math.tau)
        ctx.set_source_rgba(1, 1, 1, al)
        ctx.fill_preserve()
        ctx.set_source_rgba(1.0, 0.23, 0.19, al)
        ctx.set_line_width(2.5)
        ctx.stroke()

        # Center origin badge
        rounded_rect(ctx, cx - 96, cy - 26, 192, 52, 2)
        ctx.set_source_rgba(0.055, 0.055, 0.068, 0.96 * al)
        ctx.fill_preserve()
        ctx.set_source_rgba(0.32, 0.32, 0.36, al)
        ctx.set_line_width(1.2)
        ctx.stroke()
        draw_text(ctx, cx, cy - 17, "ORIGIN · JAPAN", "JetBrains Mono Bold 8.5", (0.55, 0.55, 0.60, al), center_x=True)
        draw_text(ctx, cx, cy - 1, "Tonkotsu Ramen", "Inter Bold 13", (1, 1, 1, al), center_x=True)

        # Right telemetry card
        is_tomyum = lt >= 2.32
        snap_p = ease_out_back(prog(lt, 2.32, 2.68)) if is_tomyum else ease_out_back(prog(lt, 0.95, 1.35))
        draw_text(ctx, rx, ry - 70, "02 / 6-AXIS FLAVOR COMPASS", "JetBrains Mono Bold 13", (1.0, 0.32, 0.28, al))
        draw_text(ctx, rx, ry - 40, "Drag toward any flavor.\nKeep the dish's soul.", "Inter Bold 34", (1, 1, 1, al), max_w=rw, line_spacing=1.08)

        card_y = ry + 86 + (1.0 - clamp(snap_p)) * 18
        ca = clamp(snap_p) * al
        if ca > 0.02:
            rounded_rect(ctx, rx, card_y, rw, 200, 3)
            ctx.set_source_rgba(0.065, 0.065, 0.082, 0.96 * ca)
            ctx.fill_preserve()
            ctx.set_source_rgba(1.0, 0.23, 0.19, 0.85 * ca)
            ctx.set_line_width(1.6)
            ctx.stroke()

            if not is_tomyum:
                tag_l, title_l, sub_l, chips = (
                    "🇲🇾  MALAYSIA · +SPICY",
                    "Sarawak Laksa",
                    "Keeps Tonkotsu Ramen's noodle-bowl soul while dialing up chili heat via sambal and lemongrass.",
                    ["+70% SPICY", "+43% AROMATIC", "+36% TANGY"],
                )
            else:
                tag_l, title_l, sub_l, chips = (
                    "🇹🇭  THAILAND · +TANGY",
                    "Tom Yum Goong",
                    "Shifts Tonkotsu Ramen's brothy richness into electric lime, galangal, and kaffir lime brightness.",
                    ["+76% TANGY", "+60% SPICY", "+45% AROMATIC"],
                )
            draw_text(ctx, rx + 24, card_y + 20, tag_l, "JetBrains Mono Bold 11.5", (1.0, 0.36, 0.32, ca))
            draw_text(ctx, rx + 24, card_y + 48, title_l, "Inter Bold 29", (1, 1, 1, ca))
            draw_text(ctx, rx + 24, card_y + 98, sub_l, "Inter Regular 13.5", (0.68, 0.68, 0.74, ca), max_w=rw - 48, line_spacing=1.35)
            cx_chip = rx + 24
            for ch in chips:
                cw = 136
                rounded_rect(ctx, cx_chip, card_y + 152, cw, 28, 2)
                ctx.set_source_rgba(0.29, 0.87, 0.50, 0.12 * ca)
                ctx.fill_preserve()
                ctx.set_source_rgba(0.29, 0.87, 0.50, 0.45 * ca)
                ctx.set_line_width(1.0)
                ctx.stroke()
                draw_text(ctx, cx_chip + cw / 2.0, card_y + 158, ch, "JetBrains Mono Bold 9.5", (0.35, 0.90, 0.55, ca), center_x=True)
                cx_chip += cw + 12
        return

    # =======================================================================
    # SCENE 4: COOKING METHOD & TIME HORIZON (15.25s – 18.45s)
    # =======================================================================
    if t < 18.45:
        lt = t - 15.25
        s_in = ease_out_cubic(prog(lt, 0.0, 0.38))
        s_out = 1.0 - smoothstep(prog(lt, 2.80, 3.20))
        al = s_in * s_out
        draw_chrome(ctx, W, H, vertical, active_plane="craft", header_dish="🇮🇳  Butter Chicken", alpha=al)

        pad_x = 120 if not vertical else 70
        top_y = 148 if not vertical else 200
        draw_text(ctx, pad_x, top_y, "03 / COOKING METHOD & TIME HORIZON", "JetBrains Mono Bold 13", (1.0, 0.32, 0.28, al))
        draw_text(ctx, pad_x, top_y + 30, "Same flavor DNA. Any method, any clock.", "Inter Bold 38" if not vertical else "Inter Bold 32", (1, 1, 1, al), max_w=W - 2 * pad_x)

        # 7 horizontal method lanes x cook time axis (5m -> 4h)
        lanes = ["FRESH & RAW", "QUICK SKILLET", "CHARRED & GRILLED", "CRISP & FRIED", "BROTHY & NOODLE", "BAKED & ROASTED", "SLOW SIMMER"]
        mx0 = pad_x + (210 if not vertical else 180)
        mx1 = W - pad_x
        my0 = top_y + (130 if not vertical else 160)
        lane_h = 68 if not vertical else 112

        # Time vertical gridlines
        time_ticks = [(0.0, "5m"), (0.22, "15m"), (0.44, "30m"), (0.68, "1h"), (1.0, "4h")]
        for u, tlbl in time_ticks:
            tx = mx0 + u * (mx1 - mx0)
            ctx.move_to(tx + 0.5, my0 - 16); ctx.line_to(tx + 0.5, my0 + 7 * lane_h)
            ctx.set_source_rgba(1, 1, 1, 0.07 * al)
            ctx.set_line_width(1.0)
            ctx.stroke()
            draw_text(ctx, tx, my0 - 38, tlbl, "JetBrains Mono SemiBold 11", (0.50, 0.50, 0.56, al), center_x=True)

        # Lane rows
        # Sweeping crosshair: starts at Butter Chicken (lane 6, u=0.58) -> lane 1 u=0.18 (Karahi Keema) -> lane 2 u=0.25 (Spicy Chicken Bulgogi)
        if lt < 1.55:
            sw = ease_in_out_cubic(prog(lt, 0.25, 0.92))
            cur_u = 0.58 * (1 - sw) + 0.18 * sw
            cur_lane = 6.0 * (1 - sw) + 1.0 * sw
        else:
            sw = ease_in_out_cubic(prog(lt, 1.55, 2.05))
            cur_u = 0.18 * (1 - sw) + 0.26 * sw
            cur_lane = 1.0 * (1 - sw) + 2.0 * sw

        active_lane_i = int(round(cur_lane))
        for idx, lname in enumerate(lanes):
            ly = my0 + idx * lane_h
            is_act = idx == active_lane_i
            if is_act:
                ctx.rectangle(mx0, ly, mx1 - mx0, lane_h)
                ctx.set_source_rgba(1.0, 0.23, 0.19, 0.08 * al)
                ctx.fill()
            ctx.move_to(mx0, ly + 0.5); ctx.line_to(mx1, ly + 0.5)
            ctx.set_source_rgba(0.20, 0.20, 0.24, 0.65 * al)
            ctx.set_line_width(1.0)
            ctx.stroke()
            draw_text(
                ctx, pad_x, ly + lane_h * 0.5 - 8, lname,
                "JetBrains Mono Bold 10.5",
                (1.0, 0.36, 0.32, al) if is_act else (0.50, 0.50, 0.55, al),
            )

        # Origin pin (Butter Chicken)
        ox = mx0 + 0.58 * (mx1 - mx0)
        oy = my0 + 6.5 * lane_h
        ctx.arc(ox, oy, 7, 0, math.tau)
        ctx.set_source_rgba(0.75, 0.75, 0.80, 0.8 * al)
        ctx.fill()
        draw_text(ctx, ox + 14, oy - 10, "🇮🇳 Butter Chicken · 45m", "Inter SemiBold 12", (0.72, 0.72, 0.78, al))

        # Active crosshair + swept path
        cx_p = mx0 + cur_u * (mx1 - mx0)
        cy_p = my0 + (cur_lane + 0.5) * lane_h
        ctx.move_to(ox, oy); ctx.line_to(cx_p, cy_p)
        ctx.set_source_rgba(1.0, 0.23, 0.19, 0.80 * al)
        ctx.set_line_width(2.2)
        ctx.stroke()

        # Crosshair lines
        ctx.set_source_rgba(1.0, 0.23, 0.19, 0.38 * al)
        ctx.set_line_width(1.0)
        ctx.move_to(cx_p, my0); ctx.line_to(cx_p, my0 + 7 * lane_h)
        ctx.move_to(mx0, cy_p); ctx.line_to(mx1, cy_p)
        ctx.stroke()

        ctx.arc(cx_p, cy_p, 14, 0, math.tau)
        ctx.set_source_rgba(1.0, 0.23, 0.19, 0.25 * al)
        ctx.fill()
        ctx.arc(cx_p, cy_p, 7, 0, math.tau)
        ctx.set_source_rgba(1, 1, 1, al)
        ctx.fill_preserve()
        ctx.set_source_rgba(1.0, 0.23, 0.19, al)
        ctx.set_line_width(2.5)
        ctx.stroke()

        # Floating result card next to crosshair
        if lt >= 0.85:
            is_bulgogi = lt >= 1.98
            cp = ease_out_back(prog(lt, 1.98, 2.30) if is_bulgogi else prog(lt, 0.85, 1.18))
            ca = clamp(cp) * al
            card_w = 430 if not vertical else 500
            card_h = 114
            ccx = min(mx1 - card_w - 10, cx_p + 28)
            ccy = cy_p - card_h * 0.5
            rounded_rect(ctx, ccx, ccy, card_w, card_h, 3)
            ctx.set_source_rgba(0.06, 0.06, 0.078, 0.96 * ca)
            ctx.fill_preserve()
            ctx.set_source_rgba(1.0, 0.23, 0.19, 0.90 * ca)
            ctx.set_line_width(1.6)
            ctx.stroke()
            if not is_bulgogi:
                kicker, title, note = "QUICK SKILLET · 12 MIN", "🇵🇰  Chicken Karahi Keema", "High-heat skillet sear · same spiced tomato-ginger soul"
            else:
                kicker, title, note = "CHARRED & GRILLED · 17 MIN", "🇰🇷  Spicy Chicken Bulgogi", "Open-flame char · same fiery-savory poultry heart"
            draw_text(ctx, ccx + 18, ccy + 14, kicker, "JetBrains Mono Bold 10.5", (1.0, 0.36, 0.32, ca))
            draw_text(ctx, ccx + 18, ccy + 38, title, "Inter Bold 21", (1, 1, 1, ca))
            draw_text(ctx, ccx + 18, ccy + 76, note, "Inter Regular 11.5", (0.65, 0.65, 0.72, ca), max_w=card_w - 36)
        return

    # =======================================================================
    # SCENE 5: TECH SPECS & OUTRO CTA (18.45s – 22.0s)
    # =======================================================================
    lt = t - 18.45
    s_in = ease_out_expo(prog(lt, 0.0, 0.65))
    draw_chrome(ctx, W, H, vertical)

    # Subtle pulsing globe silhouette centered behind brand
    draw_animated_globe(ctx, rings, borders, W * 0.5, H * 0.50, min(W, H) * 0.42, 24, 20 + lt * 12, None, None, alpha=0.22 * s_in)

    g = cairo.RadialGradient(W * 0.5, H * 0.46, 20, W * 0.5, H * 0.46, max(W, H) * 0.45)
    g.add_color_stop_rgba(0.0, 1.0, 0.23, 0.19, 0.14 * s_in)
    g.add_color_stop_rgba(1.0, 0.035, 0.035, 0.043, 0.0)
    ctx.set_source(g)
    ctx.paint()

    cy = H * 0.35 if not vertical else H * 0.37

    # Glossy cloche globe logo
    logo_s = 78 if not vertical else 88
    ctx.save()
    sc = 0.80 + 0.20 * ease_out_back(prog(lt, 0.05, 0.55))
    ctx.translate(W * 0.5, cy - 30)
    ctx.scale(sc, sc)
    draw_globe_logo(ctx, -logo_s / 2.0, -logo_s / 2.0, logo_s)
    ctx.restore()

    # Giant URL
    p_url = ease_out_expo(prog(lt, 0.18, 0.75))
    draw_text(
        ctx, W * 0.5, cy + 32 + (1 - p_url) * 26,
        'foodmap<span foreground="#FF3B30">.lol</span>',
        f"Inter Bold {84 if not vertical else 72}",
        (1, 1, 1, p_url), center_x=True, markup=True,
    )

    p_tag = ease_out_cubic(prog(lt, 0.45, 1.00))
    draw_text(
        ctx, W * 0.5, cy + (176 if not vertical else 166) + (1 - p_tag) * 18,
        "Translate any dish across 213 countries.",
        f"Inter Medium {26 if not vertical else 22}",
        (0.80, 0.80, 0.85, p_tag), center_x=True,
    )

    # 4 crisp architectural stat pills
    stats_items = [
        ("19,000", "WORLD DISHES"),
        ("213", "COUNTRIES"),
        ("4.5 MB", "LOCAL NEURAL NET"),
        ("60 FPS", "ZERO API CALLS"),
    ]
    if not vertical:
        pw, ph, pgap = 240, 82, 20
        sx0 = (W - (4 * pw + 3 * pgap)) / 2.0
        sy0 = cy + 252
        for idx, (big, sub) in enumerate(stats_items):
            sp = ease_out_back(prog(lt, 0.65 + idx * 0.10, 1.15 + idx * 0.10))
            if sp <= 0.01:
                continue
            sa = clamp(sp)
            px = sx0 + idx * (pw + pgap)
            py = sy0 + (1 - sa) * 20
            rounded_rect(ctx, px, py, pw, ph, 2)
            ctx.set_source_rgba(0.06, 0.06, 0.075, 0.92 * sa)
            ctx.fill_preserve()
            ctx.set_source_rgba(0.22, 0.22, 0.26, sa)
            ctx.set_line_width(1.0)
            ctx.stroke()
            draw_text(ctx, px + pw / 2.0, py + 14, big, "Inter Bold 24", (1, 1, 1, sa), center_x=True)
            draw_text(ctx, px + pw / 2.0, py + 52, sub, "JetBrains Mono Bold 9.5", (1.0, 0.36, 0.32, sa), center_x=True)
    else:
        pw, ph, pgap = 380, 96, 20
        sx0 = (W - (2 * pw + pgap)) / 2.0
        sy0 = cy + 252
        for idx, (big, sub) in enumerate(stats_items):
            sp = ease_out_back(prog(lt, 0.65 + idx * 0.10, 1.15 + idx * 0.10))
            if sp <= 0.01:
                continue
            sa = clamp(sp)
            col, row = idx % 2, idx // 2
            px = sx0 + col * (pw + pgap)
            py = sy0 + row * (ph + pgap) + (1 - sa) * 20
            rounded_rect(ctx, px, py, pw, ph, 2)
            ctx.set_source_rgba(0.06, 0.06, 0.075, 0.92 * sa)
            ctx.fill_preserve()
            ctx.set_source_rgba(0.22, 0.22, 0.26, sa)
            ctx.set_line_width(1.0)
            ctx.stroke()
            draw_text(ctx, px + pw / 2.0, py + 18, big, "Inter Bold 28", (1, 1, 1, sa), center_x=True)
            draw_text(ctx, px + pw / 2.0, py + 60, sub, "JetBrains Mono Bold 11", (1.0, 0.36, 0.32, sa), center_x=True)

    # Subtle creator credit at bottom
    p_cr = ease_out_cubic(prog(lt, 1.10, 1.65))
    draw_text(
        ctx, W * 0.5, H - 82,
        'made by <span foreground="#E4E4E7">tensorfish</span>   ·   x.com/tensorfish',
        "JetBrains Mono Medium 12", (0.52, 0.52, 0.58, p_cr), center_x=True, markup=True,
    )


def render_video(fmt: str) -> Path:
    vertical = fmt == "vertical"
    W, H = (1080, 1920) if vertical else (1920, 1080)
    out_mp4 = PROMO_DIR / ("foodmap-promo-9x16.mp4" if vertical else "foodmap-promo-16x9.mp4")
    wav_path = PROMO_DIR / "_soundtrack.wav"

    if not wav_path.exists():
        print("Synthesizing 48kHz stereo soundtrack...")
        synthesize_soundtrack(wav_path)

    rings, borders = load_globe_geometry()
    surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, W, H)
    ctx = cairo.Context(surf)

    cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo", "-pixel_format", "bgra",
        "-video_size", f"{W}x{H}", "-framerate", str(FPS),
        "-i", "pipe:0",
        "-i", str(wav_path),
        "-c:v", "libx264", "-preset", "medium", "-crf", "17",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k",
        "-movflags", "+faststart",
        "-shortest",
        str(out_mp4),
    ]
    print(f"Rendering {out_mp4.name} ({W}x{H} @ {FPS}fps, {TOTAL_FRAMES} frames)...")
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
    assert proc.stdin is not None

    # Also save 4 keyframe PNG stills for instant visual QC on landscape
    qc_frames = {90: "scene1_hook", 560: "scene2_globe", 815: "scene3_flavor", 1045: "scene4_method", 1230: "scene5_outro"}
    for f in range(TOTAL_FRAMES):
        t = f / FPS
        render_frame(ctx, W, H, vertical, t, rings, borders)
        surf.flush()
        proc.stdin.write(surf.get_data())
        if not vertical and f in qc_frames:
            surf.write_to_png(str(PROMO_DIR / f"_qc_{qc_frames[f]}.png"))

    proc.stdin.close()
    ret = proc.wait()
    assert ret == 0, f"ffmpeg exited with code {ret}"
    print(f"Done: {out_mp4} ({out_mp4.stat().st_size / 1048576:.2f} MB)")
    return out_mp4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--format", choices=["landscape", "vertical", "both"], default="both")
    args = ap.parse_args()
    if args.format in ("landscape", "both"):
        render_video("landscape")
    if args.format in ("vertical", "both"):
        render_video("vertical")
    # Clean temporary WAV
    wav = PROMO_DIR / "_soundtrack.wav"
    if wav.exists():
        wav.unlink()


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Render crisp 1200x630 Open Graph / Twitter Card PNG for foodmap.lol
using PyCairo + PangoCairo (Inter + JetBrains Mono + Noto Color Emoji)
and real Natural Earth 110m globe geometry from app/public/js/globeLand.js."""

import math
import re
from pathlib import Path
import cairo
import gi
gi.require_version("Pango", "1.0")
gi.require_version("PangoCairo", "1.0")
from gi.repository import Pango, PangoCairo

ROOT = Path(__file__).resolve().parent.parent


def load_globe_geometry():
    land_src = (ROOT / "app/public/js/globeLand.js").read_text("utf-8")
    scale_m = re.search(r"GLOBE_LAND_SCALE\s*=\s*(\d+)", land_src)
    scale = float(scale_m.group(1)) if scale_m else 20.0
    m = re.search(r"GLOBE_LAND_RINGS\s*=\s*new\s+Int16Array\(\[([^\]]+)\]\)", land_src)
    nums = [int(x) for x in m.group(1).split(",") if x.strip()]
    rings = []
    cur = []
    inv = 1.0 / scale
    i = 0
    while i < len(nums):
        if nums[i] == -32768:
            if len(cur) >= 9:
                rings.append(cur)
            cur = []
            i += 1
        else:
            lat = math.radians(nums[i] * inv)
            lon = math.radians(nums[i + 1] * inv)
            cl = math.cos(lat)
            cur.extend((cl * math.sin(lon), math.sin(lat), cl * math.cos(lon)))
            i += 2
    if len(cur) >= 9:
        rings.append(cur)

    bord_src = (ROOT / "app/public/js/globeBorders.js").read_text("utf-8")
    bm = re.search(r"GLOBE_BORDER_ARCS\s*=\s*new\s+Int16Array\(\[([^\]]+)\]\)", bord_src)
    bnums = [int(x) for x in bm.group(1).split(",") if x.strip()]
    borders = []
    cur = []
    binv = 1.0 / 10.0
    i = 0
    while i < len(bnums):
        if bnums[i] == -32768:
            if len(cur) >= 6:
                borders.append(cur)
            cur = []
            i += 1
        else:
            lat = math.radians(bnums[i] * binv)
            lon = math.radians(bnums[i + 1] * binv)
            cl = math.cos(lat)
            cur.extend((cl * math.sin(lon), math.sin(lat), cl * math.cos(lon)))
            i += 2
    if len(cur) >= 6:
        borders.append(cur)
    return rings, borders


def latlon_xyz(lat_deg, lon_deg):
    lat = math.radians(lat_deg)
    lon = math.radians(lon_deg)
    cl = math.cos(lat)
    return (cl * math.sin(lon), math.sin(lat), cl * math.cos(lon))


def draw_text(ctx, x, y, text, font_desc, color=(1, 1, 1, 1), max_w=None, line_spacing=1.12, align=Pango.Alignment.LEFT, markup=False):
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
    ctx.save()
    ctx.set_source_rgba(*color)
    ctx.move_to(x, y)
    PangoCairo.show_layout(ctx, layout)
    ctx.restore()
    _, logical = layout.get_pixel_extents()
    return logical.width, logical.height


def rounded_rect(ctx, x, y, w, h, r=2.0):
    ctx.new_sub_path()
    ctx.arc(x + w - r, y + r, r, -math.pi / 2, 0)
    ctx.arc(x + w - r, y + h - r, r, 0, math.pi / 2)
    ctx.arc(x + r, y + h - r, r, math.pi / 2, math.pi)
    ctx.arc(x + r, y + r, r, math.pi, 3 * math.pi / 2)
    ctx.close_path()


def draw_globe_logo(ctx, x, y, size=34):
    s = size / 32.0
    ctx.save()
    ctx.translate(x, y)
    ctx.scale(s, s)
    # Knob
    ctx.arc(16, 6.2, 3.0, 0, math.tau)
    ctx.set_source_rgb(1.0, 0.23, 0.19)
    ctx.fill()
    # Dome
    ctx.save()
    ctx.arc(16, 22, 11, math.pi, 0)
    ctx.close_path()
    g = cairo.RadialGradient(12, 14, 1, 16, 18, 12)
    g.add_color_stop_rgb(0.0, 0.49, 0.83, 0.99)
    g.add_color_stop_rgb(0.45, 0.01, 0.52, 0.78)
    g.add_color_stop_rgb(1.0, 0.05, 0.12, 0.34)
    ctx.set_source(g)
    ctx.fill_preserve()
    ctx.clip()
    # Green landmasses inside dome
    ctx.set_source_rgb(0.18, 0.78, 0.42)
    ctx.arc(10, 18, 4.2, 0, math.tau)
    ctx.fill()
    ctx.arc(20, 16, 5.2, 0, math.tau)
    ctx.fill()
    ctx.restore()
    # Golden orbital swoosh
    ctx.save()
    ctx.translate(16, 18)
    ctx.rotate(math.radians(-20))
    ctx.scale(1.0, 0.32)
    ctx.arc(0, 0, 13.5, 0, math.pi)
    ctx.set_source_rgb(0.98, 0.78, 0.12)
    ctx.set_line_width(3.4)
    ctx.stroke()
    ctx.restore()
    # Platter
    rounded_rect(ctx, 2.5, 21.5, 27, 4.2, 2.1)
    ctx.set_source_rgb(0.88, 0.91, 0.95)
    ctx.fill()
    ctx.restore()


def draw_3d_globe(ctx, rings, borders, cx, cy, R, center_lat, center_lon, arcs=None):
    # Rotate longitude by +center_lon around Y so (lat=0, lon=center_lon) faces +Z (camera)
    # Wait: x = cl*sin(lon), z = cl*cos(lon). To bring lon=center_lon to x1=0, z1=1:
    # x1 = x*cos(a) - z*sin(a) = sin(lon - a) => a = +center_lon!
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

    # Outer atmosphere halo
    halo = cairo.RadialGradient(cx, cy, R * 0.85, cx, cy, R * 1.25)
    halo.add_color_stop_rgba(0.0, 0.18, 0.34, 0.72, 0.22)
    halo.add_color_stop_rgba(0.55, 0.95, 0.23, 0.19, 0.08)
    halo.add_color_stop_rgba(1.0, 0.035, 0.035, 0.043, 0.0)
    ctx.arc(cx, cy, R * 1.25, 0, math.tau)
    ctx.set_source(halo)
    ctx.fill()

    # Ocean sphere
    ctx.save()
    ctx.arc(cx, cy, R, 0, math.tau)
    ocean = cairo.RadialGradient(cx - R * 0.32, cy - R * 0.32, R * 0.06, cx, cy, R)
    ocean.add_color_stop_rgb(0.0, 0.10, 0.16, 0.27)
    ocean.add_color_stop_rgb(0.55, 0.055, 0.085, 0.15)
    ocean.add_color_stop_rgb(1.0, 0.028, 0.042, 0.075)
    ctx.set_source(ocean)
    ctx.fill_preserve()
    ctx.clip()

    # Graticule
    ctx.set_source_rgba(0.58, 0.64, 0.72, 0.10)
    ctx.set_line_width(0.8)
    for lat in range(-60, 61, 30):
        pen = False
        for lon in range(-180, 181, 5):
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
        for lat in range(-85, 86, 5):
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
        ctx.set_source_rgb(0.135, 0.185, 0.255)
        ctx.fill_preserve()
        ctx.set_source_rgba(0.62, 0.70, 0.80, 0.34)
        ctx.set_line_width(0.85)
        ctx.stroke()

    # Country borders
    ctx.set_source_rgba(0.62, 0.70, 0.80, 0.17)
    ctx.set_line_width(0.55)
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
    ctx.set_source_rgba(0.58, 0.65, 0.76, 0.36)
    ctx.set_line_width(1.3)
    ctx.stroke()

    # Flight arcs
    if arcs:
        ox, oy, oz = latlon_xyz(*arcs["origin"])
        opx, opy, opz = proj(ox, oy, oz)
        for t_lat, t_lon, t_tag in arcs["targets"]:
            tx, ty, tz = latlon_xyz(t_lat, t_lon)
            tpx, tpy, tpz = proj(tx, ty, tz)
            # Soft glow pass + sharp core pass
            for lw, alpha in ((6.0, 0.20), (2.2, 0.94)):
                ctx.new_path()
                steps = 44
                for s in range(steps + 1):
                    u = s / steps
                    x = ox * (1 - u) + tx * u
                    y = oy * (1 - u) + ty * u
                    z = oz * (1 - u) + tz * u
                    d = math.hypot(x, y, z) or 1.0
                    lift = 1.0 + math.sin(u * math.pi) * 0.16
                    sx, sy, _ = proj(x / d * lift, y / d * lift, z / d * lift)
                    if s == 0:
                        ctx.move_to(sx, sy)
                    else:
                        ctx.line_to(sx, sy)
                ctx.set_source_rgba(1.0, 0.23, 0.19, alpha)
                ctx.set_line_width(lw)
                ctx.set_line_cap(cairo.LINE_CAP_ROUND)
                ctx.stroke()

            if tpz > -0.05:
                ctx.arc(tpx, tpy, 5.0, 0, math.tau)
                ctx.set_source_rgb(1, 1, 1)
                ctx.fill_preserve()
                ctx.set_source_rgb(1.0, 0.23, 0.19)
                ctx.set_line_width(2.0)
                ctx.stroke()

        # Origin beacon
        if opz > -0.05:
            ctx.arc(opx, opy, 16, 0, math.tau)
            ctx.set_source_rgba(1.0, 0.23, 0.19, 0.22)
            ctx.fill()
            ctx.arc(opx, opy, 7.0, 0, math.tau)
            ctx.set_source_rgb(1.0, 0.23, 0.19)
            ctx.fill_preserve()
            ctx.set_source_rgb(1, 1, 1)
            ctx.set_line_width(2.2)
            ctx.stroke()


def main():
    W, H = 1200, 630
    rings, borders = load_globe_geometry()

    surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, W, H)
    ctx = cairo.Context(surf)

    # Background Obsidian #09090B
    ctx.set_source_rgb(0.035, 0.035, 0.043)
    ctx.paint()

    # Subtle radial glow behind globe
    bg_g = cairo.RadialGradient(925, 315, 20, 925, 315, 440)
    bg_g.add_color_stop_rgba(0.0, 1.0, 0.23, 0.19, 0.10)
    bg_g.add_color_stop_rgba(0.55, 0.12, 0.23, 0.54, 0.12)
    bg_g.add_color_stop_rgba(1.0, 0.035, 0.035, 0.043, 0.0)
    ctx.set_source(bg_g)
    ctx.paint()

    # Subtle architectural grid
    ctx.set_source_rgba(1, 1, 1, 0.032)
    ctx.set_line_width(1.0)
    for gx in range(60, W, 60):
        ctx.move_to(gx + 0.5, 24); ctx.line_to(gx + 0.5, H - 24)
    for gy in range(60, H, 60):
        ctx.move_to(24, gy + 0.5); ctx.line_to(W - 24, gy + 0.5)
    ctx.stroke()

    # Real 3D Globe on right (centered on Eurasia: India -> FI, DE, PL, JP all in crisp view!)
    draw_3d_globe(
        ctx, rings, borders,
        cx=925, cy=318, R=246,
        center_lat=32, center_lon=66,
        arcs={
            "origin": (21.5, 78.5),  # India (Samosa)
            "targets": [
                (61.9, 25.7, "FI"),  # Finland
                (51.2, 10.4, "DE"),  # Germany
                (52.0, 19.1, "PL"),  # Poland
                (36.2, 138.2, "JP"), # Japan
            ],
        },
    )

    # Outer architectural frame + signal red corners
    ctx.rectangle(22.5, 22.5, W - 45, H - 45)
    ctx.set_source_rgb(0.153, 0.153, 0.165)
    ctx.set_line_width(1.0)
    ctx.stroke()

    ctx.set_source_rgb(1.0, 0.23, 0.19)
    ctx.set_line_width(2.0)
    for (x0, y0, dx, dy) in [
        (22, 22, 16, 16), (W - 22, 22, -16, 16),
        (22, H - 22, 16, -16), (W - 22, H - 22, -16, -16),
    ]:
        ctx.move_to(x0 + dx, y0); ctx.line_to(x0, y0); ctx.line_to(x0, y0 + dy)
        ctx.stroke()

    # Left Column Brand
    lx = 62
    draw_globe_logo(ctx, lx, 56, 36)
    draw_text(ctx, lx + 48, 60, "foodmap.lol", "Inter Bold 20", (1, 1, 1, 1))

    # Pill badge
    px, py, pw, ph = lx + 216, 61, 228, 26
    rounded_rect(ctx, px, py, pw, ph, 2)
    ctx.set_source_rgba(1.0, 0.23, 0.19, 0.13)
    ctx.fill_preserve()
    ctx.set_source_rgba(1.0, 0.23, 0.19, 0.50)
    ctx.set_line_width(1.0)
    ctx.stroke()
    draw_text(ctx, px + 11, py + 6, "15,000+ DISHES · 213 COUNTRIES", "JetBrains Mono Bold 8.5", (1.0, 0.38, 0.34, 1))

    # Headline
    draw_text(
        ctx, lx, 124,
        'Translate any dish\nacross <span foreground="#FF3B30">the globe.</span>',
        "Inter Bold 40", (1, 1, 1, 1), max_w=580, line_spacing=1.06, markup=True,
    )

    # Subtitle (clean 2 lines with generous breathing room)
    draw_text(
        ctx, lx, 254,
        "Spin the 3D food atlas to find any country's closest local twin to your favorite dish — powered by a 3.8 MB browser neural net.",
        "Inter Regular 13", (0.65, 0.65, 0.69, 1), max_w=548, line_spacing=1.35,
    )

    # Comparison demo panel
    bx, by, bw, bh = lx, 348, 558, 174
    rounded_rect(ctx, bx, by, bw, bh, 2)
    ctx.set_source_rgba(0.055, 0.055, 0.068, 0.94)
    ctx.fill_preserve()
    ctx.set_source_rgb(0.18, 0.18, 0.21)
    ctx.set_line_width(1.0)
    ctx.stroke()

    # Header inside panel
    draw_text(ctx, bx + 16, by + 14, 'ORIGIN · <span foreground="#FFFFFF">🇮🇳 SAMOSA (INDIA)</span>', "JetBrains Mono SemiBold 9.5", (0.50, 0.50, 0.55, 1), markup=True)
    draw_text(ctx, bx + bw - 160, by + 14, "CLOSEST LOCAL TWINS", "JetBrains Mono SemiBold 8.8", (1.0, 0.33, 0.29, 0.95))

    # Hairline
    ctx.move_to(bx + 16, by + 40); ctx.line_to(bx + bw - 16, by + 40)
    ctx.set_source_rgb(0.15, 0.15, 0.17)
    ctx.set_line_width(1.0)
    ctx.stroke()

    tiles = [
        ("🇫🇮", "FINLAND", "Lihapiirakka"),
        ("🇩🇪", "GERMANY", "Maultaschen"),
        ("🇯🇵", "JAPAN", "Japanese Pork Gyoza"),
        ("🇵🇱", "POLAND", "Polish Pierogi Ruskie"),
    ]
    for idx, (flag, cname, dname) in enumerate(tiles):
        col = idx % 2
        row = idx // 2
        tx = bx + 16 + col * 268
        ty = by + 52 + row * 56
        tw, th = 258, 46
        rounded_rect(ctx, tx, ty, tw, th, 2)
        ctx.set_source_rgb(0.085, 0.085, 0.105)
        ctx.fill_preserve()
        ctx.set_source_rgb(0.18, 0.18, 0.21)
        ctx.set_line_width(1.0)
        ctx.stroke()
        draw_text(ctx, tx + 11, ty + 8, f"{flag}  {cname}", "JetBrains Mono SemiBold 8", (0.56, 0.56, 0.62, 1))
        draw_text(ctx, tx + 11, ty + 23, dname, "Inter SemiBold 11.2", (1, 1, 1, 1), max_w=tw - 20)

    # Bottom architectural telemetry footer
    draw_text(
        ctx, lx, H - 62,
        '<span foreground="#FFFFFF">GLOBE</span>  ·  FLAVOR  ·  METHOD     <span foreground="#3F3F46">/</span>     60FPS LOCAL NEURAL NET     <span foreground="#3F3F46">/</span>     <span foreground="#FF3B30">FOODMAP.LOL</span>',
        "JetBrains Mono Medium 9.2", (0.50, 0.50, 0.55, 1), markup=True,
    )

    out = ROOT / "app/public/og-card.png"
    surf.write_to_png(str(out))
    print(f"Wrote {out} ({out.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()

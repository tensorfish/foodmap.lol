/**
 * Country Flag Utility for DOM & <canvas> (V9.0)
 * - 1-time 16x16 offscreen canvas color-pixel probe on 🇯🇵 at boot
 * - Crisp hairline-outlined native flag glyphs when supported, with sharp ISO2 mono-plate fallback
 */

let _flagEmojiSupported = null;

export function supportsFlagEmoji() {
  if (_flagEmojiSupported !== null) return _flagEmojiSupported;
  try {
    const c = document.createElement('canvas');
    c.width = 16;
    c.height = 16;
    const ctx = c.getContext('2d', { willReadFrequently: true });
    if (!ctx) {
      _flagEmojiSupported = true;
      return true;
    }
    ctx.textBaseline = 'top';
    ctx.font = '14px "Apple Color Emoji", "Segoe UI Emoji", "Noto Color Emoji", sans-serif';
    ctx.fillStyle = '#000000';
    ctx.fillText('🇯🇵', 0, 1);
    const data = ctx.getImageData(0, 0, 16, 16).data;
    // Detect any non-monochrome (colored red/crimson) pixel from the Japanese flag disc
    let hasColor = false;
    for (let i = 0; i < data.length; i += 4) {
      const a = data[i + 3];
      if (a > 40) {
        const r = data[i];
        const g = data[i + 1];
        const b = data[i + 2];
        if (Math.abs(r - g) > 28 || Math.abs(r - b) > 28 || Math.abs(g - b) > 28) {
          hasColor = true;
          break;
        }
      }
    }
    _flagEmojiSupported = hasColor;
  } catch {
    _flagEmojiSupported = true;
  }
  return _flagEmojiSupported;
}

export function iso2ToFlag(iso2) {
  const code = String(iso2 || '').trim().toUpperCase();
  if (!/^[A-Z]{2}$/.test(code)) return '';
  return String.fromCodePoint(
    0x1f1e6 + (code.charCodeAt(0) - 65),
    0x1f1e6 + (code.charCodeAt(1) - 65)
  );
}

function escHtml(s) {
  return String(s ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

/**
 * Render crisp flag HTML for DOM (with hairline dark/light edge contrast + ISO2 fallback plate)
 */
export function renderFlagHtml(flag, iso2, size = 'sm') {
  const code = String(iso2 || '').trim().toUpperCase();
  const glyph = flag || iso2ToFlag(code);
  if (glyph && supportsFlagEmoji()) {
    return `<span class="flag-glyph flag-${size}" aria-hidden="true">${escHtml(glyph)}</span>`;
  }
  if (code) {
    return `<span class="flag-badge flag-${size}" aria-hidden="true">${escHtml(code)}</span>`;
  }
  return '';
}

/**
 * Draw crisp flag on <canvas> at (x, centerY) left-aligned, returning consumed width in px
 */
export function drawFlagCanvas(ctx, flag, iso2, x, centerY, size = 12, pal = null) {
  const code = String(iso2 || '').trim().toUpperCase();
  const glyph = flag || iso2ToFlag(code);
  if (glyph && supportsFlagEmoji()) {
    ctx.save();
    ctx.font = `${size}px "Apple Color Emoji", "Segoe UI Emoji", "Noto Color Emoji", sans-serif`;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    ctx.fillText(glyph, x, centerY + 0.5);
    const w = Math.max(size + 1, ctx.measureText(glyph).width);
    ctx.restore();
    return w;
  }
  if (code) {
    const bw = Math.max(16, Math.round(size * 1.45));
    const bh = Math.max(11, Math.round(size * 0.92));
    ctx.save();
    ctx.fillStyle = pal?.surface || '#18181B';
    ctx.strokeStyle = pal?.ringOuter || 'rgba(255,255,255,0.28)';
    ctx.lineWidth = 0.9;
    ctx.fillRect(x, centerY - bh / 2, bw, bh);
    ctx.strokeRect(x + 0.5, centerY - bh / 2 + 0.5, bw - 1, bh - 1);
    ctx.font = `700 ${Math.max(7.5, Math.round(size * 0.64))}px "JetBrains Mono", ui-monospace, monospace`;
    ctx.fillStyle = pal?.ink || '#FFFFFF';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(code, x + bw / 2, centerY + 0.5);
    ctx.restore();
    return bw;
  }
  return 0;
}

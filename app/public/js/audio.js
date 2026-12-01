/**
 * Tactile Web Audio micro-soundscape + subtle mobile haptics.
 * Calm, optional, muted-safe, zero external assets.
 */

const STORAGE_KEY = 'foodmap-sound-v1';

class TactileAudio {
  constructor() {
    this.ctx = null;
    this.enabled = this.#loadPref();
    this.lastFocusTickAt = 0;
  }

  #loadPref() {
    try {
      const saved = localStorage.getItem(STORAGE_KEY);
      return saved === null ? true : saved === 'on';
    } catch {
      return true;
    }
  }

  setEnabled(on) {
    this.enabled = Boolean(on);
    try {
      localStorage.setItem(STORAGE_KEY, this.enabled ? 'on' : 'off');
    } catch {
      // ignore
    }
    if (this.enabled) {
      this.tick(1.0);
    }
  }

  toggle() {
    this.setEnabled(!this.enabled);
    return this.enabled;
  }

  #ensureContext() {
    if (!this.enabled) return null;
    try {
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      if (!AudioCtx) return null;
      if (!this.ctx) {
        this.ctx = new AudioCtx();
      }
      if (this.ctx.state === 'suspended') {
        this.ctx.resume().catch(() => {});
      }
      return this.ctx;
    } catch {
      return null;
    }
  }

  /** Feather-soft wooden detent when lantern focus shifts to a new dish */
  focusShift() {
    const nowMs = performance.now();
    if (nowMs - this.lastFocusTickAt < 68) return;
    this.lastFocusTickAt = nowMs;

    try {
      navigator.vibrate?.(4);
    } catch {
      // ignore
    }

    const ctx = this.#ensureContext();
    if (!ctx) return;
    const now = ctx.currentTime;

    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = 'sine';
    osc.frequency.setValueAtTime(640, now);
    osc.frequency.exponentialRampToValueAtTime(290, now + 0.016);

    gain.gain.setValueAtTime(0.0001, now);
    gain.gain.linearRampToValueAtTime(0.022, now + 0.002);
    gain.gain.exponentialRampToValueAtTime(0.0001, now + 0.018);

    osc.connect(gain);
    gain.connect(ctx.destination);
    osc.start(now);
    osc.stop(now + 0.022);
  }

  /** Crisp soft tap for presets, filters, and axis swaps */
  tick(pitch = 1.0) {
    const ctx = this.#ensureContext();
    if (!ctx) return;
    const now = ctx.currentTime;

    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = 'triangle';
    osc.frequency.setValueAtTime(920 * pitch, now);
    osc.frequency.exponentialRampToValueAtTime(340 * pitch, now + 0.018);

    gain.gain.setValueAtTime(0.0001, now);
    gain.gain.linearRampToValueAtTime(0.032, now + 0.002);
    gain.gain.exponentialRampToValueAtTime(0.0001, now + 0.022);

    osc.connect(gain);
    gain.connect(ctx.destination);
    osc.start(now);
    osc.stop(now + 0.026);
  }

  /** Warm soft two-note interval when anchoring a dish or saving to Table */
  warmChime() {
    const ctx = this.#ensureContext();
    if (!ctx) return;
    const now = ctx.currentTime;
    const notes = [440, 554.37]; // A4 -> C#5 warm major third

    notes.forEach((freq, idx) => {
      const start = now + idx * 0.055;
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = 'sine';
      osc.frequency.setValueAtTime(freq, start);

      gain.gain.setValueAtTime(0.0001, start);
      gain.gain.linearRampToValueAtTime(0.024, start + 0.014);
      gain.gain.exponentialRampToValueAtTime(0.0001, start + 0.24);

      osc.connect(gain);
      gain.connect(ctx.destination);
      osc.start(start);
      osc.stop(start + 0.26);
    });
  }
}

export const audio = new TactileAudio();

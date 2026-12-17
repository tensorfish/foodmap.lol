/**
 * Lazy-loaded verified Wikimedia Commons food photograph index for foodmap.lol.
 * Loaded silently in the background after the interactive globe boots so the
 * core model bundle and startup latency remain completely unaffected.
 */

const MANIFEST_URL = '/data/dish_images.json?v=16.3';

let manifest = null;
let loadPromise = null;
const readyListeners = new Set();

function commonsFileFromPath(relPath) {
  const parts = String(relPath || '').split('/');
  // thumb/<a>/<ab>/<Encoded_File>/<width>px-...  OR  <a>/<ab>/<Encoded_File>
  if (parts[0] === 'thumb' && parts.length >= 4) return parts[3];
  if (parts.length >= 3) return parts[2];
  return parts[parts.length - 1] || '';
}

export function loadDishImages() {
  if (loadPromise) return loadPromise;
  loadPromise = fetch(MANIFEST_URL, { credentials: 'same-origin' })
    .then((res) => (res.ok ? res.json() : null))
    .then((data) => {
      if (data && data.items && typeof data.base === 'string') {
        manifest = data;
        for (const fn of readyListeners) {
          try {
            fn(manifest);
          } catch {}
        }
        readyListeners.clear();
      }
      return manifest;
    })
    .catch(() => null);
  return loadPromise;
}

export function onDishImagesReady(fn) {
  if (manifest) {
    fn(manifest);
    return;
  }
  readyListeners.add(fn);
}

export function getDishImage(variantId) {
  if (!manifest || !variantId) return null;
  const entry = manifest.items[variantId];
  if (!Array.isArray(entry) || entry.length < 5) return null;
  const [relPath, author, licIdx, width, height] = entry;
  if (!relPath) return null;
  const filePart = commonsFileFromPath(relPath);
  return {
    src: `${manifest.base}${relPath}`,
    fileUrl: filePart && manifest.commons ? `${manifest.commons}${filePart}` : '',
    author: author || 'Wikimedia Commons',
    license: manifest.licenses?.[licIdx] || 'CC BY-SA',
    width: Number(width) || 500,
    height: Number(height) || 333,
  };
}

/**
 * Bind progressive fade-in and silent failure removal to any rendered dish photos.
 * Keeps broken-image placeholders and empty boxes completely out of the UI.
 */
export function hydrateDishMedia(root) {
  if (!root) return;
  const imgs = root.querySelectorAll('img[data-dish-photo]');
  for (const img of imgs) {
    const frame = img.closest('[data-dish-photo-frame]');
    const removeFrame = () => {
      const summaryRow = frame?.closest('.gcmp-summary-row');
      frame?.remove();
      if (summaryRow && summaryRow.children.length === 0) {
        summaryRow.remove();
      }
    };
    const markLoaded = () => {
      if (img.naturalWidth > 0) {
        img.classList.add('is-loaded');
        frame?.classList.add('is-loaded');
      } else {
        removeFrame();
      }
    };
    const handleError = () => {
      removeFrame();
    };
    if (img.complete) {
      if (img.naturalWidth > 0) markLoaded();
      else handleError();
    } else {
      img.addEventListener('load', markLoaded, { once: true });
      img.addEventListener('error', handleError, { once: true });
    }
  }
}

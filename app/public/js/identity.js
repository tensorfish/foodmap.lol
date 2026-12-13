// A variant is the ISO country and full catalog title, not a row number,
// external entity (several variants can share one), or fuzzy search key.
export function variantId(iso2, name) {
  if (typeof iso2 !== 'string' || !/^[A-Za-z]{2}$/.test(iso2) || typeof name !== 'string') {
    throw new TypeError('Expected a two-letter country code and dish title');
  }
  const title = name.trim().replace(/\s+/g, ' ').normalize('NFC').toLowerCase();
  if (!title) throw new TypeError('Expected a nonempty dish title');
  // Escape literal hyphens, underscores, punctuation and accents before
  // replacing spaces. Unlike a lossy slug, this is injective on normalized titles.
  const slug = title.replace(/[^a-z0-9 ]/gu, ch => `_${ch.codePointAt(0).toString(16)}_`).replaceAll(' ', '-');
  return `v1-${iso2.toLowerCase()}-${slug}`;
}

export function buildVariantIndex({ kitchens, dishes }) {
  const rows = new Map();
  const ids = dishes.map(([name, kitchen], row) => {
    const id = variantId(kitchens[kitchen].iso2, name);
    if (rows.has(id)) throw new Error(`Duplicate variant ${id} at rows ${rows.get(id)} and ${row}`);
    rows.set(id, row);
    return id;
  });
  return {
    idFor: row => Number.isInteger(row) ? ids[row] : undefined,
    rowFor: id => rows.get(id),
  };
}

import json
import unittest
from collections import Counter

from v15_round34_catalog_families import CAT_IDX, MODEL_DIR, DishesBin, repair


class CatalogFamilies(unittest.TestCase):
    def test_reviewed_bundle(self):
        atlas = json.loads((MODEL_DIR / 'atlas.json').read_text(encoding='utf-8'))
        db = DishesBin(MODEL_DIR / 'dishes.bin')
        rows = atlas['dishes']
        by_name = {d[0]: i for i, d in enumerate(rows)}
        for category, cases in {
            'flatbread_pizza_pancake': ['Danish Rye Bread', 'Czech Veka White Bread'],
            'dumpling_filled': ['Alsatian Onion Tart', 'Bahraini Samboosa (Spiced Vegetable Pastries)'],
            'dessert_sweet': ['Frango Mint Shortbread Cookies', 'Mint Rice Cake', 'Liberian Rice Bread'],
            'crisp_fried': ['Fry-Fry Sweet Plantain and Beans'],
            'egg_skillet': ['Scrambled Eggs with Truffle'],
            'grilled_roasted_seared': ['Fresh Ham with Tuscan Bread Stuffing'],
        }.items():
            for name in cases:
                self.assertEqual(db.cat[by_name[name]], CAT_IDX[category], name)
        cookie = by_name['Frango Mint Shortbread Cookies']
        self.assertTrue(rows[cookie][5])
        self.assertFalse(db.meat_all[cookie])
        self.assertNotIn(atlas['ingredients'].index('chicken'), rows[cookie][7])
        counts = Counter()
        for i, d in enumerate(rows):
            counts.update(d[7])
            sweet = d[9] == 3
            self.assertEqual(sweet, bool(db.dessert[i]), d[0])
            self.assertEqual(sweet, bool(db.dish_flags[i] & 1), d[0])
            self.assertEqual(sweet, db.cat[i] == CAT_IDX['dessert_sweet'], d[0])
            if db.lineage[i] != 255:
                self.assertEqual(sweet, 31 <= db.lineage[i] <= 41 or db.lineage[i] == 47, d[0])
        self.assertEqual(atlas['ingCounts'], [counts[j] for j in range(len(atlas['ingredients']))])
        before = json.dumps(atlas), db.to_bytes()
        repair(atlas, db)
        self.assertEqual(before, (json.dumps(atlas), db.to_bytes()))


if __name__ == '__main__':
    unittest.main()

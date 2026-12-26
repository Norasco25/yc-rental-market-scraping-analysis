"""Tests for the title and neighbourhood parsing in src/clean.py.

Run from the repository root:  python -m unittest discover tests
"""
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from clean import (  # noqa: E402
    bedrooms_from_title,
    normalise_neighbourhood,
    sqft_from_title,
)


class TestBedroomsFromTitle(unittest.TestCase):
    def test_studio_is_zero_bedrooms(self):
        self.assertEqual(bedrooms_from_title("Sunny studio near the park"), 0.0)

    def test_br_notation(self):
        self.assertEqual(bedrooms_from_title("Spacious 2BR in Astoria"), 2.0)

    def test_bedroom_word(self):
        self.assertEqual(bedrooms_from_title("Bright 3 bedroom duplex"), 3.0)

    def test_missing_is_nan(self):
        self.assertTrue(math.isnan(bedrooms_from_title("Nice apartment, great light")))


class TestSqftFromTitle(unittest.TestCase):
    def test_sq_ft_with_comma(self):
        self.assertEqual(sqft_from_title("Loft, 1,200 sq ft, exposed brick"), 1200.0)

    def test_square_feet_wording(self):
        self.assertEqual(sqft_from_title("900 square feet of space"), 900.0)

    def test_implausibly_small_rejected(self):
        self.assertTrue(math.isnan(sqft_from_title("Tiny 150 sq ft nook")))

    def test_missing_is_nan(self):
        self.assertTrue(math.isnan(sqft_from_title("Charming prewar unit")))


class TestNormaliseNeighbourhood(unittest.TestCase):
    def test_alias_expanded(self):
        self.assertEqual(
            normalise_neighbourhood("bed-stuy", "Brooklyn"), "Bedford-Stuyvesant"
        )

    def test_case_normalised(self):
        self.assertEqual(normalise_neighbourhood("ASTORIA", "Queens"), "Astoria")

    def test_first_of_slash_list_kept(self):
        self.assertEqual(
            normalise_neighbourhood("Harlem / Morningside Heights", "Manhattan"),
            "Harlem",
        )

    def test_directions_become_unspecified(self):
        self.assertEqual(
            normalise_neighbourhood("near J train", "Queens"), "Queens (unspecified)"
        )

    def test_unhyphenated_bedford_stuyvesant_merged(self):
        self.assertEqual(
            normalise_neighbourhood("Bedford Stuyvesant", "Brooklyn"),
            "Bedford-Stuyvesant",
        )

    def test_misspelt_elmhurst_merged(self):
        self.assertEqual(normalise_neighbourhood("Elmhurt", "Queens"), "Elmhurst")

    def test_borough_label_becomes_unspecified(self):
        self.assertEqual(
            normalise_neighbourhood("Brooklyn", "Brooklyn"), "Brooklyn (unspecified)"
        )



class TestParserEdgeCases(unittest.TestCase):
    def test_explicit_bedrooms_beat_studio_word(self):
        self.assertEqual(bedrooms_from_title("2BR near a studio building"), 2.0)

    def test_two_digit_bedrooms(self):
        self.assertEqual(bedrooms_from_title("10 bedroom house"), 10.0)

    def test_sqft_without_space(self):
        self.assertEqual(sqft_from_title("Bright 1200sqft loft"), 1200.0)


if __name__ == "__main__":
    unittest.main()

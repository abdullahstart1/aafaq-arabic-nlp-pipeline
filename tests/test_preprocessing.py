import unittest

from functions import preprocess_bert


class PreprocessingTests(unittest.TestCase):
    def test_removes_diacritics_tatweel_and_extra_spaces(self):
        self.assertEqual(preprocess_bert("  أَهْلًــا   بالعالم 😀 "), "أهلا بالعالم")

    def test_expands_religious_ligature(self):
        self.assertEqual(preprocess_bert("ﷲ"), "الله")


if __name__ == "__main__":
    unittest.main()

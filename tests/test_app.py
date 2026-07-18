import unittest
from unittest.mock import patch

import app as application


class ApplicationTests(unittest.TestCase):
    def setUp(self):
        self.client = application.app.test_client()

    def test_home_page_loads(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"AAFAQ Arabic NLP System", response.data)

    def test_empty_question_is_rejected(self):
        response = self.client.post("/", data={"text": "   "})
        self.assertEqual(response.status_code, 400)

    @patch.object(application, "generate_translation", side_effect=lambda text: f"EN: {text}")
    @patch.object(application, "answer_question", return_value="إجابة تجريبية")
    @patch.object(
        application,
        "classify_text",
        return_value={"predicted_class": "البيئة والطاقة", "confidence": 0.91},
    )
    def test_pipeline_result_with_mocked_components(self, _classify, _answer, _translate):
        response = self.client.post("/", data={"text": "ما أهمية الطاقة؟"})
        self.assertEqual(response.status_code, 200)
        self.assertIn("91.00%", response.get_data(as_text=True))


if __name__ == "__main__":
    unittest.main()

from fastapi.testclient import TestClient
from api.app import app
import unittest

client = TestClient(app)

class TestAPI(unittest.TestCase):
    def test_health_check(self):
        response = client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"status": "healthy"})
    
    def test_get_recommendations(self):
        # Test getting recommendations for a user
        response = client.get("/recommendations/1")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertIn("recommendations", data)
        self.assertIsInstance(data["recommendations"], list)
    
    def test_model_metrics(self):
        # Test getting model metrics
        response = client.get("/metrics")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertIn("metrics", data)
    
    def test_invalid_user(self):
        # Test error handling for invalid user
        response = client.get("/recommendations/-1")
        self.assertEqual(response.status_code, 400)
    
    def test_training_disabled(self):
        self.assertEqual(client.post("/train").status_code, 501)
        self.assertFalse(client.get("/model/health").json()["neural_model_loaded"])

    def test_filtered_results_and_scores(self):
        from api.app import SEEN
        result = client.post("/recommend", json={"user_id": 1, "filters": {"category": "Shoes"}}).json()
        self.assertEqual(len(result["scores"]), 5)
        self.assertEqual(len(result["recommendations"]), 5)
        self.assertEqual(result["scores"], sorted(result["scores"], reverse=True))
        for item in result["recommendations"]:
            self.assertEqual(item["category"], "Shoes")
            self.assertNotIn(item["item_id"], SEEN[1])
        self.assertEqual(client.post("/recommend", json={"user_id": 1, "filters": {"bad": "x"}}).status_code, 422)
        self.assertEqual(client.get("/recommendations/999999").status_code, 200)

    def test_ab_test_assignment(self):
        response = client.get("/experiment/assign/1")
        self.assertEqual(response.status_code, 200)
        self.assertIn(response.json()["variant"], ["A", "B"])
        self.assertFalse(response.json()["active"])

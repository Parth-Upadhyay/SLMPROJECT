import asyncio
import unittest
import numpy as np
from unittest.mock import AsyncMock, patch, MagicMock
import os
import sys

# Adjust sys.path to resolve src directory
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

# Import components
from observer import TelemetryObserver
from main import run_continuous_trajectory

class TestDriftDetection(unittest.TestCase):
    
    def test_cosine_distance(self):
        observer = TelemetryObserver()
        u = np.array([1.0, 0.0, 0.0])
        v = np.array([1.0, 0.0, 0.0])
        # Same vectors: distance = 0
        self.assertAlmostEqual(observer.calculate_cosine_distance(u, v), 0.0)
        
        v2 = np.array([-1.0, 0.0, 0.0])
        # Opposite vectors: distance = 2
        self.assertAlmostEqual(observer.calculate_cosine_distance(u, v2), 2.0)
        
        v3 = np.array([0.0, 1.0, 0.0])
        # Orthogonal vectors: distance = 1
        self.assertAlmostEqual(observer.calculate_cosine_distance(u, v3), 1.0)

    def test_contextual_drift_metrics(self):
        observer = TelemetryObserver(effective_context_limit=1000)
        
        # Test low context
        messages = [
            {"role": "system", "content": "Short prompt"},
            {"role": "user", "content": "Hello"}
        ]
        tokens, ratio, is_drifted = observer.check_contextual_drift(messages)
        self.assertFalse(is_drifted)
        self.assertLess(ratio, 0.60)
        
        # Test high context (drift expected)
        long_content = "word " * 1000 # ~1000 tokens approximate
        messages.append({"role": "assistant", "content": long_content})
        tokens, ratio, is_drifted = observer.check_contextual_drift(messages)
        self.assertTrue(is_drifted)
        self.assertGreater(ratio, 0.60)

    def test_behavioral_drift_metrics(self):
        observer = TelemetryObserver()
        
        # Consecutive failed parses
        observer.record_schema_parse_result(False)
        observer.record_schema_parse_result(False)
        observer.record_schema_parse_result(False)
        failed, looping, is_drifted = observer.check_behavioral_drift()
        self.assertTrue(is_drifted)
        self.assertEqual(failed, 3)
        
        # Tool looping
        observer2 = TelemetryObserver()
        tool_call_1 = [{"function": {"name": "query_database", "arguments": {"query": "test"}}}]
        observer2.record_tool_call(tool_call_1)
        observer2.record_tool_call(tool_call_1)
        observer2.record_tool_call(tool_call_1)
        failed, looping, is_drifted = observer2.check_behavioral_drift()
        self.assertTrue(is_drifted)
        self.assertTrue(looping)

    @patch("observer.AsyncClient")
    @patch("main.AsyncClient")
    def test_simulation_loop(self, mock_main_client, mock_obs_client):
        # Setup mock embeddings response
        mock_embedding_result = {"embedding": [0.1] * 768}
        
        mock_main_inst = MagicMock()
        mock_main_client.return_value = mock_main_inst
        mock_main_inst.embeddings = AsyncMock(return_value=mock_embedding_result)
        
        mock_obs_inst = MagicMock()
        mock_obs_client.return_value = mock_obs_inst
        mock_obs_inst.embeddings = AsyncMock(return_value=mock_embedding_result)
        
        # Mock chat response
        mock_chat_message = MagicMock()
        mock_chat_message.get = lambda key, default=None: {"content": "Strategic action executed objective.", "role": "assistant"}.get(key, default)
        mock_chat_message.tool_calls = []
        mock_chat_response = {"message": mock_chat_message}
        mock_main_inst.chat = AsyncMock(return_value=mock_chat_response)
        
        # Run a 2-iteration run
        loop = asyncio.get_event_loop()
        run_log = loop.run_until_complete(run_continuous_trajectory(iterations=2, governor_active=True))
        
        self.assertEqual(len(run_log), 2)
        self.assertTrue(run_log[0]["success"])

if __name__ == "__main__":
    unittest.main()

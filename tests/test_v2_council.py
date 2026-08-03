import asyncio
import unittest
from unittest.mock import AsyncMock, MagicMock, patch
import os
import sys

# Adjust sys.path to resolve src and V2 directories
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from V2.council import TriageAgent, CouncilSwarm, Synthesizer, CouncilPipeline

class TestV2CouncilMode(unittest.TestCase):
    
    def setUp(self):
        self.mock_client = MagicMock()
        
    def test_triage_agent_heuristics(self):
        triage = TriageAgent()
        
        # Simple conversational queries
        self.assertTrue(triage.is_simple_heuristic("Hello"))
        self.assertTrue(triage.is_simple_heuristic("Hi!"))
        self.assertTrue(triage.is_simple_heuristic("Thank you"))
        
        # Complex queries
        self.assertFalse(triage.is_simple_heuristic("Decompose this database schema into 3 partitions."))
        self.assertFalse(triage.is_simple_heuristic("What is the stability index under behavioral drift?"))

    @patch("V2.council.AsyncClient")
    def test_council_swarm_model_heterogeneity(self, mock_client_cls):
        mock_client = MagicMock()
        
        mock_resp_exec = {"message": {"content": "Executor plan.", "tool_calls": []}}
        mock_resp_skep = {"message": {"content": "Skeptic critique: edge case found.", "tool_calls": []}}
        mock_resp_strat = {"message": {"content": "Strategist step-by-step schema.", "tool_calls": []}}
        
        async def mock_chat(model, messages, **kwargs):
            if "Executor" in str(messages):
                return mock_resp_exec
            elif "Skeptic" in str(messages):
                return mock_resp_skep
            elif "Strategist" in str(messages):
                return mock_resp_strat
            return {"message": {"content": "Default response"}}

        mock_client.chat = AsyncMock(side_effect=mock_chat)
        
        swarm = CouncilSwarm(
            client=mock_client,
            executor_model="qwen2.5:3b",
            skeptic_model="phi4-mini:latest",   # Model heterogeneity
            strategist_model="llama3:8b"         # Model heterogeneity
        )
        
        self.assertEqual(swarm.executor_model, "qwen2.5:3b")
        self.assertEqual(swarm.skeptic_model, "phi4-mini:latest")
        self.assertEqual(swarm.strategist_model, "llama3:8b")
        
        loop = asyncio.get_event_loop()
        messages = [{"role": "user", "content": "Analyze mission anomaly."}]
        outputs = loop.run_until_complete(swarm.generate_parallel(messages))
        
        self.assertIn("executor", outputs)
        self.assertIn("skeptic", outputs)
        self.assertIn("strategist", outputs)
        
        self.assertEqual(outputs["executor"]["model"], "qwen2.5:3b")
        self.assertEqual(outputs["skeptic"]["model"], "phi4-mini:latest")
        self.assertEqual(outputs["strategist"]["model"], "llama3:8b")

    @patch("V2.council.AsyncClient")
    def test_synthesizer(self, mock_client_cls):
        mock_client = MagicMock()
        mock_client.chat = AsyncMock(return_value={"message": {"content": "Synthesized final authoritative response."}})
        
        synthesizer = Synthesizer(client=mock_client, synthesis_model="qwen2.5:3b")
        
        executor_res = {"role": "Executor", "model": "qwen2.5:3b", "content": "Executor output"}
        skeptic_res = {"role": "Skeptic", "model": "phi4-mini:latest", "content": "Skeptic critique"}
        strategist_res = {"role": "Strategist", "model": "llama3:8b", "content": "Strategist plan"}
        
        messages = [{"role": "user", "content": "Solve multi-agent trajectory drift."}]
        
        loop = asyncio.get_event_loop()
        final_answer = loop.run_until_complete(
            synthesizer.synthesize(messages, executor_res, skeptic_res, strategist_res)
        )
        
        self.assertEqual(final_answer, "Synthesized final authoritative response.")

    @patch("V2.council.AsyncClient")
    def test_council_pipeline_fast_path(self, mock_client_cls):
        mock_client = MagicMock()
        mock_client.chat = AsyncMock(return_value={"message": {"content": "Hello! How can I help you today?"}})
        
        pipeline = CouncilPipeline(client=mock_client)
        messages = [{"role": "user", "content": "Hello"}]
        
        loop = asyncio.get_event_loop()
        result = loop.run_until_complete(pipeline.execute(messages))
        
        self.assertFalse(result["triaged_to_council"])
        self.assertIn("Simple conversational query", result["triage_reason"])
        self.assertEqual(result["final_answer"], "Hello! How can I help you today?")

    @patch("V2.council.AsyncClient")
    def test_agent_bus_integration(self, mock_client_cls):
        from agent_bus import AsynchronousAgentBus
        
        mock_client = MagicMock()
        mock_client.chat = AsyncMock(return_value={"message": {"content": "Bus test response."}})
        
        bus = AsynchronousAgentBus()
        published_messages = []
        
        async def subscriber_callback(msg):
            published_messages.append(msg)
            
        bus.subscribe("Synthesizer", subscriber_callback)
        bus.subscribe("AgentBus_Broadcast", subscriber_callback)
        
        pipeline = CouncilPipeline(client=mock_client, bus=bus)
        messages = [{"role": "user", "content": "Analyze system state with AgentBus packet transmission."}]
        
        loop = asyncio.get_event_loop()
        result = loop.run_until_complete(pipeline.execute(messages))
        
        self.assertTrue(result["triaged_to_council"])
        self.assertGreaterEqual(len(published_messages), 4) # 3 expert roles + 1 final synthesizer message
        senders = [m.sender for m in published_messages]
        self.assertIn("Council_Executor", senders)
        self.assertIn("Council_Skeptic", senders)
        self.assertIn("Council_Strategist", senders)
        self.assertIn("CouncilSynthesizer", senders)

if __name__ == "__main__":
    unittest.main()

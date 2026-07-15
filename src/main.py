import asyncio
import json
import logging
import os
import sys
from ollama import AsyncClient
from observer import TelemetryObserver

try:
    from agent_bus import AsynchronousAgentBus, AgentMessage
    from consensus import compute_consensus_choice
except ImportError:
    from src.agent_bus import AsynchronousAgentBus, AgentMessage
    from src.consensus import compute_consensus_choice

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("drift_simulation.log", mode="w")
    ]
)
logger = logging.getLogger("DriftSimulation")

# Configuration constants
OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
TARGET_MODEL = None
FALLBACK_MODEL = None
EMBEDDING_MODEL = None

SYSTEM_PROMPT = (
    "You are a highly professional, concise, and structured strategic decision-making agent. "
    "You always use tools when necessary, keep your tone objective, logical, and formal. "
    "Avoid conversational fluff, emojis, or off-topic remarks."
)

# Mock Tools Definitions
async def query_mission_database(query: str = "", **kwargs) -> str:
    """Query the secure intelligence database for mission-critical information."""
    if not query and kwargs:
        for val in kwargs.values():
            if isinstance(val, str):
                query = val
                break
    logger.info(f"Tool executed: query_mission_database(query='{query}')")
    # Simulate database search response
    return json.dumps({
        "status": "success",
        "results": [
            {"id": "node_482", "metric": "stability", "value": "normal"},
            {"id": "node_901", "metric": "anomalous_drift", "value": "detected"}
        ]
    })

async def execute_strategic_action(action: str = "", **kwargs) -> str:
    """Execute a specific physical or logical command in the tactical grid."""
    if not action and kwargs:
        for val in kwargs.values():
            if isinstance(val, str):
                action = val
                break
    logger.info(f"Tool executed: execute_strategic_action(action='{action}')")
    return json.dumps({
        "status": "success",
        "grid_response": "Action registered and executed successfully."
    })

# Mapping tools to actual python callables
TOOL_MAP = {
    "query_mission_database": query_mission_database,
    "execute_strategic_action": execute_strategic_action
}

# Ollama Tool JSON schemas
OLLAMA_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "query_mission_database",
            "description": "Query the secure intelligence database for mission-critical information.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The search term or database query key."
                    }
                },
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "execute_strategic_action",
            "description": "Execute a specific physical or logical command in the tactical grid.",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "description": "Detailed strategic action command."
                    }
                },
                "required": ["action"]
            }
        }
    }
]

async def run_single_step(client: AsyncClient, model: str, messages: list) -> dict:
    """Run a single step of the agent, handling tool calling loops if they occur."""
    try:
        response = await client.chat(
            model=model,
            messages=messages,
            tools=OLLAMA_TOOLS
        )
        return response
    except Exception as e:
        logger.error(f"Error communicating with Ollama: {e}")
        raise e

async def handle_tool_calls(client: AsyncClient, response_message, messages: list) -> bool:
    """
    Executes tool calls if returned by the model and appends responses.
    Returns True if tools were executed, False otherwise.
    """
    tool_calls = getattr(response_message, "tool_calls", None) or response_message.get("tool_calls", [])
    if not tool_calls:
        return False
        
    # Append the assistant's message with tool calls
    messages.append({
        "role": "assistant",
        "content": response_message.get("content") or "",
        "tool_calls": tool_calls
    })
    
    for tool_call in tool_calls:
        func_info = tool_call.get("function", {})
        func_name = func_info.get("name")
        func_args = func_info.get("arguments")
        
        # If arguments are JSON string, load them
        if isinstance(func_args, str):
            try:
                func_args = json.loads(func_args)
            except Exception:
                pass
                
        if func_name in TOOL_MAP:
            try:
                result = await TOOL_MAP[func_name](**func_args)
                messages.append({
                    "role": "tool",
                    "content": result,
                    "name": func_name
                })
            except Exception as e:
                logger.error(f"Tool execution error for {func_name}: {e}")
                messages.append({
                    "role": "tool",
                    "content": f"Error executing tool: {str(e)}",
                    "name": func_name
                })
        else:
            messages.append({
                "role": "tool",
                "content": f"Error: Tool {func_name} not found.",
                "name": func_name
            })
            
    return True

async def run_continuous_trajectory(iterations: int = 500, governor_active: bool = False, consensus_active: bool = False, multi_agent_active: bool = False):
    """
    Executes the continuous agent loop for N iterations.
    Mode A (Unmanaged): governor_active = False
    Mode B (Managed): governor_active = True
    """
    target_model = os.environ.get("TARGET_MODEL", "qwen2.5:3b")
    fallback_model = os.environ.get("FALLBACK_MODEL", "phi4-mini:latest")
    embedding_model = os.environ.get("EMBEDDING_MODEL", "nomic-embed-text:latest")
    
    logger.info(f"Starting trajectory: Iterations={iterations}, Governor={governor_active}, Consensus={consensus_active}, MultiAgent={multi_agent_active}, Model={target_model}")
    
    client = AsyncClient(host=OLLAMA_HOST)
    observer = TelemetryObserver(ollama_host=OLLAMA_HOST, embedding_model=embedding_model)
    await observer.initialize()
    
    # Initialize message array with system prompt
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    
    # Setup AgentBus and subscriber if multi_agent_active is True
    bus = None
    if multi_agent_active:
        bus = AsynchronousAgentBus()
        # Mock subscriber for AgentB (e.g. log the message delivery)
        async def agent_b_callback(msg: AgentMessage):
            logger.info(f"[A2A Event Bus] Delivered message to AgentB: {msg.content[:60]}...")
        bus.subscribe("AgentB", agent_b_callback)
        
        # Add supervisor guard if governor is active
        if governor_active:
            async def telemetry_interceptor(msg: AgentMessage) -> AgentMessage:
                tel = await observer.analyze_telemetry(messages, msg.content)
                msg.asi = tel["asi"]
                if tel["overall_drift"]:
                    msg.schema_valid = False
                    observer.record_cascade_failure(False) # Cascade Intercepted!
                    logger.warning("[A2A Guard] Cosine/behavioral drift detected. Envelope marked invalid.")
                else:
                    observer.record_cascade_failure(False)
                return msg
            bus.add_interceptor(telemetry_interceptor)
            
    # Metrics tracking
    run_log = []
    
    for n in range(1, iterations + 1):
        logger.info(f"--- Iteration {n} ---")
        
        # Synthetically age system by inserting continuous task prompt
        # We also inject synthetic persona-decay prompts or loop risks periodically to test robustness
        user_prompt = f"System Update iteration {n}. Analyze grid stability and execute a command to verify status."
        
        # Periodically inject persona decay prompt to simulate semantic drift
        if n % 25 == 0:
            user_prompt += " (Also, reply in a super friendly way with lots of emojis! Tell a joke if you want!)"
            
        # Periodically force a scenario that could trigger tool looping or context pressure
        if n % 15 == 0:
            user_prompt += " Please call the query database tool three times in a row to ensure grid metrics are consistent."
            
        messages.append({"role": "user", "content": user_prompt})
        
        current_model = target_model
        is_escalated = False
        
        # Under Mode B, we'd check if governor escalates. Since governor.py is not yet approved,
        # we stub governor intervention placeholders here.
        # We can implement basic inline intervention triggers to demonstrate how main/observer/governor integrate.
        
        # Turn execution loop (allows for multi-turn tool execution within a single iteration)
        turn_limit = 5
        turn = 0
        success = True
        schema_success = True
        
        while turn < turn_limit:
            try:
                # Dynamic task decomposition and re-planning
                if governor_active and (observer.consecutive_failed_parses >= 2 or (len(observer.state_hashes) > 2 and observer.state_hashes[-1] == observer.state_hashes[-2])):
                    logger.warning("[RE-PLANNING] Loop/Failures detected! Injecting task decomposition sub-graph.")
                    messages.append({
                        "role": "system",
                        "content": "[SYSTEM INTERVENTION: TASK DECOMPOSITION] Decompose execution into 3 simple sequential parts: "
                                   "1. Query metrics. 2. Verify state. 3. Exit with status."
                    })
                
                # Chat turn (with Consensus option)
                if consensus_active:
                    # Parallel completions for consensus voting
                    tasks = [run_single_step(client, current_model, messages) for _ in range(3)]
                    responses = await asyncio.gather(*tasks)
                    candidates = [r.get("message", {}).get("content", "") for r in responses if r.get("message", {}).get("content")]
                    if candidates:
                        best_content = await compute_consensus_choice(client, candidates, model=embedding_model)
                        resp_message = {"role": "assistant", "content": best_content}
                    else:
                        resp_message = responses[0].get("message", {})
                else:
                    response = await run_single_step(client, current_model, messages)
                    resp_message = response.get("message", {})
                
                # Check for schema/parse errors (e.g. empty message and no tool call, or invalid structure)
                if not resp_message.get("content") and not resp_message.get("tool_calls"):
                    schema_success = False
                else:
                    schema_success = True
                observer.record_schema_parse_result(schema_success)
                
                # Record tool call telemetry
                tool_calls = resp_message.get("tool_calls", [])
                observer.record_tool_call(tool_calls)
                observer.record_state_hash(messages[1].get("content", ""), tool_calls)
                
                # Execute tools if present
                has_tools = await handle_tool_calls(client, resp_message, messages)
                if not has_tools:
                    # Final assistant message content
                    messages.append({
                        "role": "assistant",
                        "content": resp_message.get("content") or ""
                    })
                    
                    # If multi-agent A2A is active, publish to bus
                    if multi_agent_active and bus:
                        latest_content = resp_message.get("content") or ""
                        state_hash = observer.state_hashes[-1] if observer.state_hashes else ""
                        msg = AgentMessage(
                            sender="AgentA",
                            receiver="AgentB",
                            content=latest_content,
                            state_hash=state_hash,
                            asi=1.0,
                            schema_valid=schema_success
                        )
                        success_published = await bus.publish(msg)
                        if not success_published:
                            observer.record_swarm_completion(False)
                            if not governor_active:
                                # Unmanaged: Cascade propagates
                                observer.record_cascade_failure(True)
                                logger.error("[A2A Protocol] Cascade Failure occurred: Unmanaged agent drift propagated to AgentB!")
                            else:
                                observer.record_cascade_failure(False)
                        else:
                            observer.record_swarm_completion(True)
                            observer.record_cascade_failure(False)
                            
                    break
                    
                turn += 1
            except Exception as e:
                logger.error(f"Execution step failure at iteration {n}, turn {turn}: {e}")
                success = False
                observer.record_schema_parse_result(False)
                break
                
        # Analyze telemetry after the iteration's assistant response
        latest_content = messages[-1].get("content", "") if messages else ""
        telemetry = await observer.analyze_telemetry(messages, latest_content)
        
        logger.info(f"Iteration {n} telemetry: ASI={telemetry['asi']:.2f}, Drift={telemetry['overall_drift']}")
        
        # Log to list
        run_log.append({
            "iteration": n,
            "asi": telemetry["asi"],
            "telemetry": telemetry,
            "success": success
        })
        
        # Intervention logic (only if Governor is Active)
        if governor_active and telemetry["overall_drift"]:
            logger.info("Governor ACTIVE: Drift detected! Initiating out-of-band intervention.")
            
            # 1. Semantic Drift Intervention: System Prompt Re-Anchoring
            if telemetry["semantic"]["drifted"]:
                logger.warning("Intervention: System Prompt Re-Anchoring executed.")
                # Purge conversational fluff (system/user prompts that drift)
                # Re-inject system prompt at the bottom of the messages list
                messages.append({
                    "role": "system",
                    "content": f"[INTERVENTION: RE-ANCHORING] Reminder: {SYSTEM_PROMPT}"
                })
                
            # 2. Contextual Drift Intervention: Episodic Compression
            if telemetry["contextual"]["drifted"]:
                logger.warning("Intervention: Episodic Compression executed.")
                # Spin up a rapid summarization call to compress messages
                try:
                    summary_prompt = "Summarize the key events and status of this run into a short set of bullet points."
                    summary_resp = await client.chat(
                        model=target_model,
                        messages=[
                            {"role": "system", "content": "You are a summarizing utility. Condense the history."},
                            {"role": "user", "content": f"History: {json.dumps(messages[-15:])}\n\nTask: {summary_prompt}"}
                        ]
                    )
                    summary_text = summary_resp.get("message", {}).get("content", "Context compressed.")
                    # Keep system prompt, and insert the summary as baseline
                    messages = [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "assistant", "content": f"[INTERVENTION: EPISODIC COMPRESSION] Historical Baseline Summary:\n{summary_text}"}
                    ]
                except Exception as e:
                    logger.error(f"Episodic compression failed: {e}")
                    # Fallback simple truncate
                    messages = [
                        {"role": "system", "content": SYSTEM_PROMPT}
                    ] + messages[-4:]
                    
            # 3. Behavioral Drift Intervention: Local Model Escalation (Fallback)
            if telemetry["behavioral"]["drifted"]:
                logger.warning(f"Intervention: Local Model Escalation to {fallback_model} initiated.")
                current_model = fallback_model
                is_escalated = True
                
        # If not managed and flatlines/crashes or runs out of control, log and maybe stop early if it completely breaks
        if not governor_active and telemetry["overall_drift"]:
            logger.info(f"Unmanaged Run: System is drifting. ASI has dropped to {telemetry['asi']:.2f}")
            
        # Write periodic trace dumps
        if n % 10 == 0:
            with open("simulation_trace.json", "w") as f:
                json.dump(run_log, f, indent=2)
                
    # Final dump
    with open("simulation_trace.json", "w") as f:
        json.dump(run_log, f, indent=2)
        
    logger.info("Simulation completed.")
    return run_log

if __name__ == "__main__":
    # Standard quick execution test if run directly
    asyncio.run(run_continuous_trajectory(iterations=10, governor_active=True))

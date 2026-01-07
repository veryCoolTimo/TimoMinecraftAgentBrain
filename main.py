import logging
import yaml
from pathlib import Path
from contextlib import asynccontextmanager
from dotenv import load_dotenv

# Load .env file
load_dotenv()

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from models import (
    DecideRequest, DecideResponse,
    HealthResponse, StatusResponse, Action,
    FeedbackRequest, ActionStatus,
    BehaviorMode, SetModeRequest, MODE_DESCRIPTIONS,
    SaveLocationRequest
)
from llm_client import LLMClient
from decision import DecisionEngine

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Load config
config_path = Path(__file__).parent / "config.yaml"
if config_path.exists():
    with open(config_path) as f:
        config = yaml.safe_load(f)
else:
    config = {}

# Global instances
llm_client: LLMClient = None
decision_engine: DecisionEngine = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup and shutdown events"""
    global llm_client, decision_engine

    logger.info("Starting TimoAgent Brain Service...")

    # Initialize LLM client
    llm_client = LLMClient(config.get("llm", {}))
    await llm_client.check_health()

    # Initialize decision engine
    decision_engine = DecisionEngine(llm_client, config)

    logger.info(f"Brain service ready on {config.get('server', {}).get('host', '127.0.0.1')}:{config.get('server', {}).get('port', 8765)}")

    yield

    logger.info("Shutting down Brain Service...")


# Create FastAPI app
app = FastAPI(
    title="TimoAgent Brain",
    description="AI Brain Service for Minecraft NPC",
    version="1.0.0",
    lifespan=lifespan
)

# CORS middleware (for testing)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    return HealthResponse(status="ok", version="1.0.0")


@app.get("/status", response_model=StatusResponse)
async def get_status():
    """Get current status"""
    return StatusResponse(
        status="running",
        llm_connected=llm_client.connected if llm_client else False,
        current_goal=decision_engine.get_current_goal() if decision_engine else None,
        memory_size=decision_engine.get_memory_size() if decision_engine else 0
    )


@app.post("/decide", response_model=DecideResponse)
async def decide(request: DecideRequest):
    """Main decision endpoint - receives world state, returns actions"""
    if not decision_engine:
        raise HTTPException(status_code=503, detail="Decision engine not initialized")

    try:
        logger.info(f"Decide request - command: '{request.user_command}', players: {len(request.world_state.nearby_players)}")

        response = await decision_engine.decide(
            request.world_state,
            request.user_command
        )

        logger.info(f"Response: {len(response.actions)} actions, thought: {response.thought}")
        return response

    except Exception as e:
        logger.error(f"Decision error: {e}", exc_info=True)
        # Return safe fallback
        return DecideResponse(
            actions=[Action(type="say", text="I encountered an error, please try again.")],
            thought=f"Error: {str(e)}"
        )


@app.post("/chat")
async def direct_chat(message: str):
    """Direct chat with LLM for testing"""
    if not llm_client:
        raise HTTPException(status_code=503, detail="LLM client not initialized")

    response = await llm_client.generate(message)
    return {"response": response}


@app.post("/feedback")
async def action_feedback(request: FeedbackRequest):
    """Receive feedback about action execution from the mod"""
    if not decision_engine:
        raise HTTPException(status_code=503, detail="Decision engine not initialized")

    try:
        decision_engine.update_action_status(
            request.action_index,
            request.status,
            request.fail_reason
        )
        logger.info(f"Feedback received: action {request.action_index} -> {request.status.value}")
        return {"status": "ok"}
    except Exception as e:
        logger.error(f"Feedback error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/memory")
async def get_memory():
    """Get recent memory entries for debugging"""
    if not decision_engine:
        raise HTTPException(status_code=503, detail="Decision engine not initialized")

    entries = []
    for entry in decision_engine.memory[-10:]:
        entries.append({
            "timestamp": entry.timestamp,
            "command": entry.command,
            "thought": entry.thought,
            "actions": [a.type for a in entry.actions],
            "status": entry.status.value,
            "player": entry.player
        })
    return {"memory": entries}


@app.get("/mode")
async def get_mode():
    """Get current behavior mode"""
    if not decision_engine:
        raise HTTPException(status_code=503, detail="Decision engine not initialized")

    mode = decision_engine.get_current_mode()
    return {
        "mode": mode.value,
        "description": MODE_DESCRIPTIONS.get(mode, "Unknown mode"),
        "available_modes": [m.value for m in BehaviorMode]
    }


@app.post("/mode")
async def set_mode(request: SetModeRequest):
    """Set behavior mode"""
    if not decision_engine:
        raise HTTPException(status_code=503, detail="Decision engine not initialized")

    try:
        decision_engine.set_mode(request.mode)
        logger.info(f"Mode changed to: {request.mode.value}")
        return {
            "status": "ok",
            "mode": request.mode.value,
            "description": MODE_DESCRIPTIONS.get(request.mode, "Unknown mode")
        }
    except Exception as e:
        logger.error(f"Mode change error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/locations")
async def get_locations():
    """Get all saved locations"""
    if not decision_engine:
        raise HTTPException(status_code=503, detail="Decision engine not initialized")

    locations = decision_engine.list_locations()
    return {
        "locations": [
            {
                "name": loc.name,
                "x": loc.x,
                "y": loc.y,
                "z": loc.z,
                "saved_by": loc.saved_by,
                "description": loc.description
            }
            for loc in locations
        ]
    }


@app.post("/locations")
async def save_location(request: SaveLocationRequest):
    """Save a named location"""
    if not decision_engine:
        raise HTTPException(status_code=503, detail="Decision engine not initialized")

    decision_engine.save_location(
        request.name,
        request.x,
        request.y,
        request.z,
        description=request.description
    )
    return {"status": "ok", "name": request.name}


@app.delete("/locations/{name}")
async def delete_location(name: str):
    """Delete a saved location"""
    if not decision_engine:
        raise HTTPException(status_code=503, detail="Decision engine not initialized")

    if decision_engine.delete_location(name):
        return {"status": "ok", "deleted": name}
    else:
        raise HTTPException(status_code=404, detail=f"Location '{name}' not found")


# === Goal Management Endpoints ===

@app.get("/goals")
async def get_goals():
    """Get all goals and their status"""
    if not decision_engine:
        raise HTTPException(status_code=503, detail="Decision engine not initialized")

    return decision_engine.goal_manager.get_goals_summary()


@app.get("/goals/status")
async def get_goal_status():
    """Get human-readable status of current goal"""
    if not decision_engine:
        raise HTTPException(status_code=503, detail="Decision engine not initialized")

    return {
        "status": decision_engine.goal_manager.get_status_report()
    }


@app.post("/goals/pause")
async def pause_goal():
    """Pause the current goal"""
    if not decision_engine:
        raise HTTPException(status_code=503, detail="Decision engine not initialized")

    if decision_engine.goal_manager.pause_goal():
        return {"status": "ok", "message": "Goal paused"}
    else:
        return {"status": "error", "message": "No active goal to pause"}


@app.post("/goals/resume/{goal_id}")
async def resume_goal(goal_id: str):
    """Resume a paused goal"""
    if not decision_engine:
        raise HTTPException(status_code=503, detail="Decision engine not initialized")

    if decision_engine.goal_manager.resume_goal(goal_id):
        return {"status": "ok", "message": f"Goal {goal_id} resumed"}
    else:
        raise HTTPException(status_code=404, detail=f"Goal {goal_id} not found in paused goals")


# === Learning Endpoints ===

@app.get("/learning")
async def get_learning():
    """Get learning data summary"""
    if not decision_engine:
        raise HTTPException(status_code=503, detail="Decision engine not initialized")

    learning = decision_engine.learning
    return {
        "patterns_count": len(learning.data.patterns),
        "preferences_count": len(learning.data.preferences),
        "commands_tracked": len(learning.data.command_history),
        "common_commands": learning.get_common_commands(5),
        "top_preferences": [
            {"category": p.category, "name": p.name, "frequency": p.frequency}
            for p in learning.get_top_preferences(limit=5)
        ],
        "recent_successes": learning.data.successful_actions[-5:],
        "recent_failures": learning.data.failed_actions[-5:]
    }


@app.get("/learning/context")
async def get_learning_context():
    """Get learning context that would be sent to LLM"""
    if not decision_engine:
        raise HTTPException(status_code=503, detail="Decision engine not initialized")

    return {
        "context": decision_engine.learning.get_learning_context()
    }


if __name__ == "__main__":
    import uvicorn

    host = config.get("server", {}).get("host", "127.0.0.1")
    port = config.get("server", {}).get("port", 8765)

    uvicorn.run(app, host=host, port=port)

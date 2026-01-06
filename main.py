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
    HealthResponse, StatusResponse, Action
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


if __name__ == "__main__":
    import uvicorn

    host = config.get("server", {}).get("host", "127.0.0.1")
    port = config.get("server", {}).get("port", 8765)

    uvicorn.run(app, host=host, port=port)

from pydantic import BaseModel
from typing import Optional, List, Any
from enum import Enum


# === World State Models ===

class Position(BaseModel):
    x: float
    y: float
    z: float


class Rotation(BaseModel):
    yaw: float
    pitch: float


class InventoryItem(BaseModel):
    slot: int
    item: str
    count: int


class AgentInfo(BaseModel):
    position: Position
    rotation: Rotation
    health: float
    max_health: float
    food: int
    state: str
    goal: Optional[str] = None
    inventory: List[InventoryItem] = []
    held_item: str = "empty"


class NearbyPlayer(BaseModel):
    name: str
    x: float
    y: float
    z: float
    distance: float


class NearbyEntity(BaseModel):
    type: str
    x: float
    y: float
    z: float
    distance: float
    health: Optional[float] = None


class NearbyItem(BaseModel):
    item: str
    count: int
    x: float
    y: float
    z: float
    distance: float


class ImportantBlock(BaseModel):
    block: str
    x: int
    y: int
    z: int


class NearbyBlocks(BaseModel):
    ground: str
    important: List[ImportantBlock] = []


class CurrentAction(BaseModel):
    type: str
    progress: Optional[float] = None
    queue_size: int = 0


class WorldState(BaseModel):
    timestamp: int
    agent: AgentInfo
    current_action: CurrentAction
    nearby_players: List[NearbyPlayer] = []
    nearby_entities: List[NearbyEntity] = []
    nearby_items: List[NearbyItem] = []
    nearby_blocks: Optional[NearbyBlocks] = None


# === Action Models ===

class ActionType(str, Enum):
    SAY = "say"
    MOVE_TO = "move_to"
    LOOK_AT = "look_at"
    FOLLOW = "follow"
    STOP = "stop"
    # Future actions
    PLACE_BLOCK = "place_block"
    BREAK_BLOCK = "break_block"
    INTERACT = "interact_block"
    EQUIP = "equip"
    WAIT = "wait"


class Action(BaseModel):
    type: str
    # Optional fields for different action types
    text: Optional[str] = None  # for say
    x: Optional[float] = None   # for move_to, look_at, place_block, break_block
    y: Optional[float] = None
    z: Optional[float] = None
    radius: Optional[float] = None  # for move_to
    target: Optional[str] = None    # for follow
    distance: Optional[float] = None  # for follow
    block: Optional[str] = None     # for place_block
    item: Optional[str] = None      # for equip, pickup_item
    slot: Optional[str] = None      # for equip (mainhand, offhand, head, chest, legs, feet)
    target_type: Optional[str] = None  # for attack (zombie, skeleton, any)
    target_uuid: Optional[str] = None  # for attack (specific entity)
    range: Optional[float] = None   # for attack, pickup_item


# === Request/Response Models ===

class DecideRequest(BaseModel):
    world_state: WorldState
    user_command: str = ""
    history: List[Any] = []


class DecideResponse(BaseModel):
    actions: List[Action]
    thought: Optional[str] = None


class HealthResponse(BaseModel):
    status: str
    version: str


class StatusResponse(BaseModel):
    status: str
    llm_connected: bool
    current_goal: Optional[str]
    memory_size: int

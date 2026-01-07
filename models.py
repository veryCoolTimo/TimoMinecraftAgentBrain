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


class ChestContent(BaseModel):
    item: str
    count: int


class NearbyChest(BaseModel):
    x: int
    y: int
    z: int
    type: str = "minecraft:chest"
    contents: List[ChestContent] = []
    empty: bool = True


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
    nearby_chests: List[NearbyChest] = []


# === Action Models ===

class ActionType(str, Enum):
    SAY = "say"
    MOVE_TO = "move_to"
    LOOK_AT = "look_at"
    FOLLOW = "follow"
    STOP = "stop"
    PLACE_BLOCK = "place_block"
    BREAK_BLOCK = "break_block"
    INTERACT = "interact_block"
    EQUIP = "equip"
    WAIT = "wait"
    # Crafting & Items
    CRAFT = "craft"
    SMELT = "smelt"
    PICKUP_ITEM = "pickup_item"
    DROP_ITEM = "drop_item"
    TAKE_FROM_CHEST = "take_from_chest"
    PUT_IN_CHEST = "put_in_chest"
    # Combat
    ATTACK = "attack"


class Action(BaseModel):
    type: str
    # Optional fields for different action types
    text: Optional[str] = None  # for say
    x: Optional[float] = None   # for move_to, look_at, place_block, break_block, chest actions
    y: Optional[float] = None
    z: Optional[float] = None
    radius: Optional[float] = None  # for move_to
    target: Optional[str] = None    # for follow
    distance: Optional[float] = None  # for follow
    block: Optional[str] = None     # for place_block
    item: Optional[str] = None      # for equip, pickup_item, craft, smelt, chest actions
    count: Optional[int] = None     # for craft, take_from_chest, put_in_chest, drop_item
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


# === Memory Models ===

class ActionStatus(str, Enum):
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    SUCCESS = "success"
    FAILED = "failed"
    CANCELLED = "cancelled"


class MemoryEntry(BaseModel):
    """A single entry in the agent's memory"""
    timestamp: float  # Unix timestamp
    command: Optional[str] = None  # User command that triggered this
    thought: Optional[str] = None  # Agent's thought
    actions: List[Action] = []  # Actions taken
    status: ActionStatus = ActionStatus.PENDING
    fail_reason: Optional[str] = None  # Why it failed (if status == FAILED)
    player: Optional[str] = None  # Who gave the command


class ActionFeedback(BaseModel):
    """Feedback from the mod about action execution"""
    action_type: str
    status: ActionStatus
    fail_reason: Optional[str] = None
    timestamp: float


class FeedbackRequest(BaseModel):
    """Request to update action status"""
    action_index: int  # Which action in the last response
    status: ActionStatus
    fail_reason: Optional[str] = None


# === Behavior Modes ===

class BehaviorMode(str, Enum):
    NORMAL = "normal"       # Default balanced mode
    CAREFUL = "careful"     # Minimal destruction, check before acting
    BUILDER = "builder"     # Focus on placement accuracy
    EXPLORER = "explorer"   # Priority on scouting, mark interesting things


MODE_DESCRIPTIONS = {
    BehaviorMode.NORMAL: "Обычный режим - баланс скорости и аккуратности",
    BehaviorMode.CAREFUL: "Осторожный режим - минимум разрушений, проверка перед действием",
    BehaviorMode.BUILDER: "Режим строителя - фокус на точности размещения блоков",
    BehaviorMode.EXPLORER: "Режим исследователя - приоритет на разведку и поиск ресурсов"
}


MODE_PROMPT_ADDITIONS = {
    BehaviorMode.NORMAL: "",
    BehaviorMode.CAREFUL: """
## ОСТОРОЖНЫЙ РЕЖИМ
- Не ломай блоки без явного разрешения
- Перед действием подумай о последствиях
- Избегай опасных зон (лава, высота)
- Спрашивай подтверждение для рискованных действий
""",
    BehaviorMode.BUILDER: """
## РЕЖИМ СТРОИТЕЛЯ
- Фокусируйся на точном размещении блоков
- Проверяй координаты перед размещением
- Выравнивай постройки по сетке
- Отчитывайся о прогрессе строительства
""",
    BehaviorMode.EXPLORER: """
## РЕЖИМ ИССЛЕДОВАТЕЛЯ
- Приоритет на разведку территории
- Запоминай интересные места (руда, структуры, мобы)
- Сообщай о находках хозяину
- Избегай ненужных боёв
"""
}


class SetModeRequest(BaseModel):
    """Request to change behavior mode"""
    mode: BehaviorMode


# === Location Memory ===

class SavedLocation(BaseModel):
    """A named location saved by the agent"""
    name: str
    x: float
    y: float
    z: float
    saved_by: Optional[str] = None  # Who saved this location
    timestamp: float = 0  # When it was saved
    description: Optional[str] = None  # Optional description


class SaveLocationRequest(BaseModel):
    """Request to save a location"""
    name: str
    x: float
    y: float
    z: float
    description: Optional[str] = None


# === Chest Tags & Logistics ===

class ChestTag(BaseModel):
    """A tagged chest with purpose"""
    x: int
    y: int
    z: int
    tag: str  # "руда", "еда", "инструменты", etc.
    auto_deposit: bool = False  # Auto-deposit matching items
    items_filter: List[str] = []  # Items this chest accepts (empty = all)
    priority: int = 0  # Higher = prefer this chest


class LogisticsConfig(BaseModel):
    """Logistics system configuration"""
    auto_unload_enabled: bool = True
    auto_unload_threshold: int = 27  # Slots filled before auto-unload
    auto_eat_enabled: bool = True
    auto_eat_threshold: int = 10  # Food level to trigger eating
    return_to_base_on_full: bool = True


# === Goal Hierarchy System ===

class GoalStatus(str, Enum):
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    PAUSED = "paused"
    COMPLETED = "completed"
    FAILED = "failed"
    STUCK = "stuck"


class Subtask(BaseModel):
    """Smallest unit of work - maps to actions"""
    id: str
    description: str
    actions: List[Action] = []
    status: GoalStatus = GoalStatus.PENDING
    attempts: int = 0
    max_attempts: int = 3
    last_error: Optional[str] = None


class Task(BaseModel):
    """A task that contains subtasks"""
    id: str
    description: str
    subtasks: List[Subtask] = []
    status: GoalStatus = GoalStatus.PENDING
    current_subtask_index: int = 0
    started_at: Optional[float] = None
    timeout_seconds: Optional[float] = None  # None = no timeout


class Goal(BaseModel):
    """High-level goal that contains tasks"""
    id: str
    description: str
    command: str  # Original command that created this goal
    tasks: List[Task] = []
    status: GoalStatus = GoalStatus.PENDING
    current_task_index: int = 0
    created_at: float
    created_by: Optional[str] = None
    priority: int = 0  # Higher = more important


class GoalStack(BaseModel):
    """Stack of goals with current progress"""
    goals: List[Goal] = []
    active_goal_id: Optional[str] = None


# === Error Resilience ===

class StuckDetection(BaseModel):
    """Track if agent is stuck"""
    last_position_x: float = 0
    last_position_y: float = 0
    last_position_z: float = 0
    stuck_ticks: int = 0
    stuck_threshold: int = 100  # Ticks without movement = stuck
    last_action_time: float = 0
    action_timeout_seconds: float = 30.0

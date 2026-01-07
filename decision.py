import json
import logging
import re
import time
from typing import List, Optional, Tuple
from models import Action, WorldState, DecideResponse, MemoryEntry, ActionStatus, BehaviorMode, MODE_DESCRIPTIONS, MODE_PROMPT_ADDITIONS, SavedLocation, GoalStatus
from goal_manager import GoalManager
from learning import LearningSystem
from logistics import LogisticsSystem

logger = logging.getLogger(__name__)


class DecisionEngine:
    def __init__(self, llm_client, config: dict):
        self.llm = llm_client
        self.max_actions = config.get("limits", {}).get("max_actions_per_response", 5)
        self.memory: List[MemoryEntry] = []
        self.current_goal: Optional[str] = None
        self.last_response: Optional[DecideResponse] = None
        self.master_name = "timofemo"  # Hardcoded for now
        self.current_mode: BehaviorMode = BehaviorMode.NORMAL
        self.saved_locations: dict[str, SavedLocation] = {}  # name -> location
        self.goal_manager = GoalManager()  # Goal hierarchy and stuck detection
        self.learning = LearningSystem()  # Learning from experience
        self.logistics = LogisticsSystem()  # Chest tags and logistics

    async def decide(self, world_state: WorldState, user_command: str) -> DecideResponse:
        """Make a decision based on world state and command"""

        # Find who issued the command
        commander = None
        if world_state.nearby_players:
            commander = world_state.nearby_players[0].name

        # === Error Resilience Checks ===

        # Check if stuck (only if we have an active goal and no new command)
        if not user_command and self.goal_manager.get_active_goal():
            is_stuck = self.goal_manager.update_position(world_state)
            if is_stuck:
                return self._handle_stuck_situation(world_state)

            # Check for action timeout
            if self.goal_manager.check_action_timeout():
                return self._handle_action_timeout(world_state)

            # Check for task timeout
            if self.goal_manager.check_task_timeout():
                return self._handle_task_timeout(world_state)

        # === Logistics: Auto-unload when inventory full ===
        if not user_command and self.logistics.tagged_chests:
            inventory = world_state.agent.inventory
            slots_used = len(inventory)

            if self.logistics.should_auto_unload(slots_used):
                # Generate unload actions
                unload_actions = self.logistics.generate_unload_actions(
                    [{"item": i.item, "count": i.count} for i in inventory],
                    {"x": world_state.agent.position.x,
                     "y": world_state.agent.position.y,
                     "z": world_state.agent.position.z}
                )

                if unload_actions:
                    return DecideResponse(
                        actions=[Action(type="say", text="Инвентарь полон, разгружаюсь!")] + unload_actions[:5],
                        thought="Автовыгрузка"
                    )

        # Check for contextual commands first (pass world_state for location saving)
        contextual_response = self._handle_contextual_command(user_command, commander, world_state)
        if contextual_response:
            return contextual_response

        # Update goal if command provided
        if user_command:
            self.current_goal = user_command
            # Start action timer for new command
            self.goal_manager.start_action()
            # Record command for learning
            self.learning.record_command(user_command, commander or "unknown")

        # Build prompt with enhanced memory context, mode, locations, learning, and logistics
        learning_context = self.learning.get_learning_context()
        logistics_context = self.logistics.get_logistics_context()
        combined_context = "\n".join(filter(None, [learning_context, logistics_context]))

        prompt = self.llm.build_prompt(
            world_state.model_dump(),
            user_command,
            self._get_memory_for_prompt(),
            self.get_mode_prompt_addition(),
            self.saved_locations,
            combined_context
        )

        logger.debug(f"Prompt: {prompt[:500]}...")

        # Get LLM response
        response_text = await self.llm.generate(prompt)

        if not response_text:
            # Fallback response if LLM fails
            return self._fallback_response(world_state, user_command)

        # Parse response
        actions, thought = self._parse_response(response_text)

        # Store in memory with enhanced data
        memory_entry = MemoryEntry(
            timestamp=time.time(),
            command=user_command,
            thought=thought,
            actions=actions,
            status=ActionStatus.PENDING,
            player=commander
        )
        self.memory.append(memory_entry)

        # Trim memory
        if len(self.memory) > 100:
            self.memory = self.memory[-100:]

        # Store last response for potential repetition
        response = DecideResponse(actions=actions, thought=thought)
        self.last_response = response

        return response

    def _handle_contextual_command(self, command: str, commander: str, world_state: WorldState = None) -> Optional[DecideResponse]:
        """Handle only critical commands that can't be LLM-driven"""
        if not command:
            return None

        cmd = command.lower().strip()

        # "повтори" - needs access to last_response (technical)
        if any(w in cmd for w in ["повтори", "ещё раз", "еще раз", "снова"]):
            if self.last_response and self.last_response.actions:
                if commander == self.master_name:
                    return DecideResponse(
                        actions=[Action(type="say", text="Повторяю!")] + self.last_response.actions,
                        thought="Повторяю последнее действие"
                    )
                else:
                    return DecideResponse(
                        actions=[Action(type="say", text="Ты мне не указ")],
                        thought="Чужак просит повторить"
                    )
            else:
                return DecideResponse(
                    actions=[Action(type="say", text="Нечего повторять")],
                    thought="Нет предыдущего действия"
                )

        # "стоп" - instant safety command
        if any(w in cmd for w in ["стоп", "остановись", "хватит"]):
            if commander == self.master_name:
                return DecideResponse(
                    actions=[Action(type="say", text="Стою!"), Action(type="stop")],
                    thought="Хозяин велел остановиться"
                )
            else:
                return DecideResponse(
                    actions=[Action(type="say", text="Не указывай мне")],
                    thought="Чужак пытается остановить"
                )

        # Mode changes - state change, only master
        if "режим" in cmd:
            if commander != self.master_name:
                return DecideResponse(
                    actions=[Action(type="say", text="Только хозяин меняет режимы")],
                    thought="Чужак пытается менять режим"
                )

            if any(w in cmd for w in ["осторожн", "аккуратн"]):
                self.current_mode = BehaviorMode.CAREFUL
                return DecideResponse(
                    actions=[Action(type="say", text="Осторожный режим!")],
                    thought="Режим: осторожный"
                )
            elif "строител" in cmd:
                self.current_mode = BehaviorMode.BUILDER
                return DecideResponse(
                    actions=[Action(type="say", text="Режим строителя!")],
                    thought="Режим: строитель"
                )
            elif "исследова" in cmd:
                self.current_mode = BehaviorMode.EXPLORER
                return DecideResponse(
                    actions=[Action(type="say", text="Режим исследователя!")],
                    thought="Режим: исследователь"
                )
            elif any(w in cmd for w in ["обычн", "нормальн"]):
                self.current_mode = BehaviorMode.NORMAL
                return DecideResponse(
                    actions=[Action(type="say", text="Обычный режим!")],
                    thought="Режим: обычный"
                )

        # "запомни место как X" - state change, needs world_state
        if ("запомни" in cmd or "сохрани" in cmd) and ("место" in cmd or "точк" in cmd):
            if commander != self.master_name:
                return DecideResponse(
                    actions=[Action(type="say", text="Только хозяин сохраняет места")],
                    thought="Чужак пытается сохранить"
                )

            name_match = re.search(r'как\s+["\']?(\w+)["\']?', cmd)
            if name_match and world_state:
                name = name_match.group(1).lower()
                pos = world_state.agent.position
                self.saved_locations[name] = SavedLocation(
                    name=name,
                    x=pos.x,
                    y=pos.y,
                    z=pos.z,
                    saved_by=commander,
                    timestamp=time.time()
                )
                logger.info(f"Saved location '{name}' at {pos.x}, {pos.y}, {pos.z}")
                return DecideResponse(
                    actions=[Action(type="say", text=f"Запомнил '{name}'!")],
                    thought=f"Сохранил '{name}'"
                )

        # Goal status - needs goal_manager access
        if any(w in cmd for w in ["что делаешь", "статус задач", "чем занят"]):
            status = self.goal_manager.get_status_report()
            return DecideResponse(
                actions=[Action(type="say", text=status)],
                thought="Отчёт о текущей цели"
            )

        # Pause - needs goal_manager access
        if any(w in cmd for w in ["пауза", "подожди"]):
            if commander != self.master_name:
                return DecideResponse(
                    actions=[Action(type="say", text="Только хозяин ставит на паузу")],
                    thought="Чужак пытается паузу"
                )
            if self.goal_manager.pause_goal():
                return DecideResponse(
                    actions=[Action(type="say", text="Пауза!"), Action(type="stop")],
                    thought="Пауза цели"
                )
            return DecideResponse(
                actions=[Action(type="say", text="Нечего ставить на паузу")],
                thought="Нет активной цели"
            )

        # Resume - needs goal_manager access
        if "возобнови" in cmd:
            if commander != self.master_name:
                return DecideResponse(
                    actions=[Action(type="say", text="Только хозяин управляет")],
                    thought="Чужак пытается возобновить"
                )
            paused = self.goal_manager.paused_goals
            if paused:
                self.goal_manager.resume_goal(paused[0].id)
                return DecideResponse(
                    actions=[Action(type="say", text=f"Продолжаю: {paused[0].description}")],
                    thought="Возобновление"
                )
            return DecideResponse(
                actions=[Action(type="say", text="Нечего возобновлять")],
                thought="Нет paused задач"
            )

        # Chest tagging - "этот сундук для руды" / "пометь сундук как склад"
        if ("сундук" in cmd and ("для" in cmd or "пометь" in cmd or "это" in cmd)):
            if commander != self.master_name:
                return DecideResponse(
                    actions=[Action(type="say", text="Только хозяин помечает сундуки")],
                    thought="Чужак пытается пометить"
                )

            # Find nearest chest from world_state
            if world_state and world_state.nearby_chests:
                nearest = world_state.nearby_chests[0]

                # Extract tag from command
                tag = None
                for word in ["руд", "еда", "еды", "инструмент", "дерев", "камн", "мусор", "слитк"]:
                    if word in cmd:
                        tag = word.rstrip("аыиь")  # Normalize
                        break

                if not tag:
                    # Try to extract after "для" or "как"
                    match = re.search(r'(?:для|как)\s+(\w+)', cmd)
                    if match:
                        tag = match.group(1)

                if tag:
                    self.logistics.tag_chest(nearest.x, nearest.y, nearest.z, tag, auto_deposit=True)
                    return DecideResponse(
                        actions=[Action(type="say", text=f"Пометил сундук как '{tag}'!")],
                        thought=f"Сундук помечен: {tag}"
                    )
                else:
                    return DecideResponse(
                        actions=[Action(type="say", text="Как назвать этот сундук?")],
                        thought="Нужен тег"
                    )
            else:
                return DecideResponse(
                    actions=[Action(type="say", text="Не вижу сундуков рядом")],
                    thought="Нет сундуков"
                )

        # List chest tags - "покажи склады" / "какие сундуки"
        if any(w in cmd for w in ["склад", "сундук"]) and any(w in cmd for w in ["покажи", "какие", "где", "список"]):
            tags = self.logistics.list_tags()
            if tags:
                parts = []
                for tag, chests in tags.items():
                    coords = ", ".join([f"({c.x},{c.y},{c.z})" for c in chests])
                    parts.append(f"{tag}: {coords}")
                return DecideResponse(
                    actions=[Action(type="say", text="; ".join(parts))],
                    thought="Список складов"
                )
            else:
                return DecideResponse(
                    actions=[Action(type="say", text="Пока нет помеченных сундуков")],
                    thought="Нет тегов"
                )

        # Everything else -> let LLM decide
        return None

    def _get_memory_for_prompt(self) -> List[dict]:
        """Get memory entries formatted for prompt"""
        result = []
        for entry in self.memory[-5:]:  # Last 5 entries
            result.append({
                "command": entry.command,
                "response": entry.thought,
                "actions": [a.model_dump() for a in entry.actions],
                "status": entry.status.value if entry.status else "pending",
                "player": entry.player
            })
        return result

    def update_action_status(self, action_index: int, status: ActionStatus, fail_reason: str = None):
        """Update the status of the last action"""
        if self.memory:
            last_entry = self.memory[-1]
            last_entry.status = status
            if fail_reason:
                last_entry.fail_reason = fail_reason
            logger.info(f"Action status updated: {status.value}, reason: {fail_reason}")

            # Record for learning
            command = last_entry.command or ""
            action_type = last_entry.actions[0].type if last_entry.actions else "unknown"

            if status == ActionStatus.SUCCESS:
                self.learning.record_success(command, action_type)
            elif status == ActionStatus.FAILED:
                self.learning.record_failure(command, action_type, fail_reason or "")

    def _parse_response(self, response_text: str) -> Tuple[List[Action], Optional[str]]:
        """Parse LLM response into actions"""
        actions = []
        thought = None

        try:
            # Try to extract JSON from response
            json_match = re.search(r'\{[\s\S]*\}', response_text)
            if json_match:
                data = json.loads(json_match.group())

                thought = data.get("thought")

                raw_actions = data.get("actions", [])
                if isinstance(raw_actions, list):
                    for raw_action in raw_actions[:self.max_actions]:
                        try:
                            action = Action(**raw_action)
                            actions.append(action)
                        except Exception as e:
                            logger.warning(f"Failed to parse action {raw_action}: {e}")

        except json.JSONDecodeError as e:
            logger.warning(f"Failed to parse JSON response: {e}")
            logger.debug(f"Raw response: {response_text}")

        return actions, thought

    def _fallback_response(self, world_state: WorldState, user_command: str) -> DecideResponse:
        """Simple fallback when LLM is unavailable"""
        # Just acknowledge - don't try to replicate LLM logic
        return DecideResponse(
            actions=[Action(type="say", text="Что-то пошло не так, повтори")],
            thought="LLM fallback"
        )

    def get_current_goal(self) -> Optional[str]:
        return self.current_goal

    def get_memory_size(self) -> int:
        return len(self.memory)

    def get_current_mode(self) -> BehaviorMode:
        return self.current_mode

    def set_mode(self, mode: BehaviorMode):
        """Set behavior mode programmatically"""
        self.current_mode = mode
        logger.info(f"Mode changed to: {mode.value}")

    def get_mode_prompt_addition(self) -> str:
        """Get the prompt addition for the current mode"""
        return MODE_PROMPT_ADDITIONS.get(self.current_mode, "")

    # Location memory methods
    def save_location(self, name: str, x: float, y: float, z: float, saved_by: str = None, description: str = None):
        """Save a named location"""
        name = name.lower()
        self.saved_locations[name] = SavedLocation(
            name=name,
            x=x,
            y=y,
            z=z,
            saved_by=saved_by,
            timestamp=time.time(),
            description=description
        )
        logger.info(f"Location saved: '{name}' at {x}, {y}, {z}")

    def get_location(self, name: str) -> Optional[SavedLocation]:
        """Get a saved location by name"""
        return self.saved_locations.get(name.lower())

    def delete_location(self, name: str) -> bool:
        """Delete a saved location"""
        name = name.lower()
        if name in self.saved_locations:
            del self.saved_locations[name]
            logger.info(f"Location deleted: '{name}'")
            return True
        return False

    def list_locations(self) -> List[SavedLocation]:
        """Get all saved locations"""
        return list(self.saved_locations.values())

    # === Error Resilience Methods ===

    def _handle_stuck_situation(self, world_state: WorldState) -> DecideResponse:
        """Handle when agent is stuck"""
        subtask = self.goal_manager.get_current_subtask()
        pos = world_state.agent.position

        logger.warning(f"Agent stuck at {pos.x:.1f}, {pos.y:.1f}, {pos.z:.1f}")

        # Try to get a retry suggestion
        if subtask:
            suggestion = self.goal_manager.get_retry_suggestion(subtask)
            subtask.attempts += 1

            if subtask.attempts >= subtask.max_attempts:
                # Give up on this subtask
                self.goal_manager.complete_subtask(success=False, error="Застрял, не могу продолжить")
                return DecideResponse(
                    actions=[
                        Action(type="say", text="Застрял! Не могу выполнить задачу"),
                        Action(type="stop")
                    ],
                    thought="Застрял, задача провалена"
                )
            else:
                # Try different approach
                return DecideResponse(
                    actions=[
                        Action(type="say", text=f"Застрял... Попробую по-другому"),
                        Action(type="stop")
                    ],
                    thought=f"Попытка {subtask.attempts}/{subtask.max_attempts}: {suggestion}"
                )

        # No active subtask, just report being stuck
        return DecideResponse(
            actions=[
                Action(type="say", text="Кажется, я застрял..."),
                Action(type="stop")
            ],
            thought="Застрял без активной задачи"
        )

    def _handle_action_timeout(self, world_state: WorldState) -> DecideResponse:
        """Handle when an action takes too long"""
        logger.warning("Action timeout detected")

        subtask = self.goal_manager.get_current_subtask()
        if subtask:
            subtask.attempts += 1
            if subtask.attempts >= subtask.max_attempts:
                self.goal_manager.complete_subtask(success=False, error="Таймаут действия")
                return DecideResponse(
                    actions=[
                        Action(type="say", text="Слишком долго! Отменяю"),
                        Action(type="stop")
                    ],
                    thought="Таймаут действия, отмена"
                )

        # Reset timer and try again
        self.goal_manager.start_action()
        return DecideResponse(
            actions=[Action(type="say", text="Что-то долго... Попробую ещё")],
            thought="Таймаут, повторная попытка"
        )

    def _handle_task_timeout(self, world_state: WorldState) -> DecideResponse:
        """Handle when a task takes too long"""
        task = self.goal_manager.get_current_task()
        goal = self.goal_manager.get_active_goal()

        logger.warning(f"Task timeout: {task.description if task else 'unknown'}")

        if task and goal:
            task.status = GoalStatus.FAILED
            goal.status = GoalStatus.FAILED

            return DecideResponse(
                actions=[
                    Action(type="say", text=f"Задача '{task.description}' заняла слишком много времени!"),
                    Action(type="stop")
                ],
                thought="Таймаут задачи"
            )

        return DecideResponse(
            actions=[Action(type="stop")],
            thought="Таймаут без активной задачи"
        )

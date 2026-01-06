import json
import logging
import re
import time
from typing import List, Optional, Tuple
from models import Action, WorldState, DecideResponse, MemoryEntry, ActionStatus, BehaviorMode, MODE_DESCRIPTIONS, MODE_PROMPT_ADDITIONS, SavedLocation, GoalStatus
from goal_manager import GoalManager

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

        # Check for contextual commands first (pass world_state for location saving)
        contextual_response = self._handle_contextual_command(user_command, commander, world_state)
        if contextual_response:
            return contextual_response

        # Update goal if command provided
        if user_command:
            self.current_goal = user_command
            # Start action timer for new command
            self.goal_manager.start_action()

        # Build prompt with enhanced memory context and mode
        prompt = self.llm.build_prompt(
            world_state.model_dump(),
            user_command,
            self._get_memory_for_prompt(),
            self.get_mode_prompt_addition()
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
        """Handle special contextual commands like 'продолжай', 'отмени'"""
        if not command:
            return None

        cmd = command.lower().strip()

        # "продолжай" / "повтори" - repeat last action
        if any(w in cmd for w in ["продолжай", "повтори", "ещё раз", "еще раз", "снова"]):
            if self.last_response and self.last_response.actions:
                # Only master can repeat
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

        # "стоп" / "отмени" - stop current action
        if any(w in cmd for w in ["стоп", "отмени", "хватит", "остановись"]):
            if commander == self.master_name:
                return DecideResponse(
                    actions=[Action(type="say", text="Останавливаюсь!"), Action(type="stop")],
                    thought="Хозяин велел остановиться"
                )
            else:
                return DecideResponse(
                    actions=[Action(type="say", text="Не указывай мне")],
                    thought="Чужак пытается остановить"
                )

        # "что делал" / "что последнее" - report last action
        if any(w in cmd for w in ["что делал", "что последнее", "что было"]):
            if self.memory:
                last = self.memory[-1]
                return DecideResponse(
                    actions=[Action(type="say", text=f"Последнее: {last.thought or 'неизвестно'}")],
                    thought="Отчёт о последнем действии"
                )
            else:
                return DecideResponse(
                    actions=[Action(type="say", text="Ничего не помню")],
                    thought="Память пуста"
                )

        # Mode changes - only master can change
        if any(w in cmd for w in ["режим", "mode"]):
            if commander != self.master_name:
                return DecideResponse(
                    actions=[Action(type="say", text="Только хозяин меняет режимы")],
                    thought="Чужак пытается менять режим"
                )

            # Check which mode
            if any(w in cmd for w in ["осторожн", "careful", "аккуратн"]):
                self.current_mode = BehaviorMode.CAREFUL
                return DecideResponse(
                    actions=[Action(type="say", text="Включаю осторожный режим!")],
                    thought="Переключение на осторожный режим"
                )
            elif any(w in cmd for w in ["строител", "builder", "строй"]):
                self.current_mode = BehaviorMode.BUILDER
                return DecideResponse(
                    actions=[Action(type="say", text="Включаю режим строителя!")],
                    thought="Переключение на режим строителя"
                )
            elif any(w in cmd for w in ["исследова", "explorer", "разведк"]):
                self.current_mode = BehaviorMode.EXPLORER
                return DecideResponse(
                    actions=[Action(type="say", text="Включаю режим исследователя!")],
                    thought="Переключение на режим исследователя"
                )
            elif any(w in cmd for w in ["обычн", "normal", "стандарт"]):
                self.current_mode = BehaviorMode.NORMAL
                return DecideResponse(
                    actions=[Action(type="say", text="Возвращаюсь в обычный режим!")],
                    thought="Переключение на обычный режим"
                )
            else:
                # Report current mode
                mode_desc = MODE_DESCRIPTIONS.get(self.current_mode, "неизвестный")
                return DecideResponse(
                    actions=[Action(type="say", text=f"Текущий режим: {mode_desc}")],
                    thought="Отчёт о текущем режиме"
                )

        # Goal status commands
        # "что делаешь" / "что ты делаешь" / "статус задачи"
        if any(w in cmd for w in ["что делаешь", "что ты делаешь", "статус задач", "чем занят"]):
            status = self.goal_manager.get_status_report()
            return DecideResponse(
                actions=[Action(type="say", text=status)],
                thought="Отчёт о текущей цели"
            )

        # Pause command - "пауза" / "подожди"
        if any(w in cmd for w in ["пауза", "подожди", "приостанов"]):
            if commander != self.master_name:
                return DecideResponse(
                    actions=[Action(type="say", text="Только хозяин ставит на паузу")],
                    thought="Чужак пытается поставить на паузу"
                )

            if self.goal_manager.pause_goal():
                return DecideResponse(
                    actions=[Action(type="say", text="Ставлю задачу на паузу"), Action(type="stop")],
                    thought="Пауза текущей цели"
                )
            else:
                return DecideResponse(
                    actions=[Action(type="say", text="Нечего ставить на паузу")],
                    thought="Нет активной цели для паузы"
                )

        # Resume command - "продолжи задачу" / "возобнови"
        if any(w in cmd for w in ["возобнови", "продолжи задачу", "верни задачу"]):
            if commander != self.master_name:
                return DecideResponse(
                    actions=[Action(type="say", text="Только хозяин управляет задачами")],
                    thought="Чужак пытается возобновить"
                )

            paused = self.goal_manager.paused_goals
            if paused:
                # Resume the most recent paused goal
                self.goal_manager.resume_goal(paused[0].id)
                return DecideResponse(
                    actions=[Action(type="say", text=f"Возобновляю: {paused[0].description}")],
                    thought="Возобновление задачи"
                )
            else:
                return DecideResponse(
                    actions=[Action(type="say", text="Нет приостановленных задач")],
                    thought="Нечего возобновлять"
                )

        # Location commands - only master can save
        # "запомни это место как X" / "сохрани точку X"
        if any(w in cmd for w in ["запомни", "сохрани"]) and any(w in cmd for w in ["место", "точк", "локаци"]):
            if commander != self.master_name:
                return DecideResponse(
                    actions=[Action(type="say", text="Только хозяин сохраняет места")],
                    thought="Чужак пытается сохранить место"
                )

            # Try to extract location name
            # Patterns: "как база", "как 'база'", "как \"база\""
            name_match = re.search(r'как\s+["\']?(\w+)["\']?', cmd)
            if name_match and world_state:
                name = name_match.group(1).lower()
                # Get current agent position and save it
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
                    actions=[Action(type="say", text=f"Запомнил! '{name}' на {pos.x:.0f}, {pos.y:.0f}, {pos.z:.0f}")],
                    thought=f"Сохранил точку '{name}'"
                )
            else:
                return DecideResponse(
                    actions=[Action(type="say", text="Как назвать это место?")],
                    thought="Нужно имя для локации"
                )

        # "иди на базу" / "иди к шахте" - go to saved location
        if any(w in cmd for w in ["иди на", "иди к", "иди в", "телепорт на", "к точке"]):
            # Try to find location name in command
            for loc_name, location in self.saved_locations.items():
                if loc_name in cmd.lower():
                    return DecideResponse(
                        actions=[
                            Action(type="say", text=f"Иду к '{loc_name}'!"),
                            Action(type="move_to", x=location.x, y=location.y, z=location.z)
                        ],
                        thought=f"Иду к сохранённой точке '{loc_name}'"
                    )

        # "где база" / "покажи точки" - list or find locations
        if any(w in cmd for w in ["где", "покажи точк", "список мест", "какие точки"]):
            # Check if asking about specific location
            for loc_name, location in self.saved_locations.items():
                if loc_name in cmd.lower():
                    return DecideResponse(
                        actions=[Action(type="say", text=f"'{loc_name}' на {location.x:.0f}, {location.y:.0f}, {location.z:.0f}")],
                        thought=f"Координаты точки '{loc_name}'"
                    )

            # List all locations
            if self.saved_locations:
                loc_list = ", ".join(self.saved_locations.keys())
                return DecideResponse(
                    actions=[Action(type="say", text=f"Знаю места: {loc_list}")],
                    thought="Список сохранённых мест"
                )
            else:
                return DecideResponse(
                    actions=[Action(type="say", text="Пока не знаю никаких мест")],
                    thought="Нет сохранённых мест"
                )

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
        """Generate smart rule-based response when LLM unavailable"""
        actions = []
        thought = "Rule-based response"
        cmd = user_command.lower() if user_command else ""

        # Find nearest player
        nearest_player = None
        if world_state.nearby_players:
            nearest_player = world_state.nearby_players[0]

        # === Rule-based command parsing ===

        # Greetings
        if any(w in cmd for w in ["привет", "hello", "hi", "хай", "здравствуй", "приветик"]):
            if nearest_player:
                actions.append(Action(type="say", text=f"Привет, {nearest_player.name}! Чем могу помочь?"))
                actions.append(Action(type="look_at", x=nearest_player.x, y=nearest_player.y + 1.5, z=nearest_player.z))
            else:
                actions.append(Action(type="say", text="Привет! Я TimoAgent, твой помощник."))
            thought = "Greeting detected"

        # Come here / follow
        elif any(w in cmd for w in ["иди сюда", "come", "ко мне", "подойди", "follow", "следуй", "за мной"]):
            if nearest_player:
                actions.append(Action(type="say", text=f"Иду к тебе, {nearest_player.name}!"))
                actions.append(Action(type="follow", target=nearest_player.name, distance=2.0))
            else:
                actions.append(Action(type="say", text="Не вижу никого рядом..."))
            thought = "Follow command detected"

        # Stop
        elif any(w in cmd for w in ["стоп", "stop", "стой", "остановись", "хватит"]):
            actions.append(Action(type="say", text="Окей, останавливаюсь."))
            actions.append(Action(type="stop"))
            thought = "Stop command detected"

        # Go to coordinates (simple parsing)
        elif any(w in cmd for w in ["иди к", "go to", "иди на", "телепорт"]):
            # Try to parse coordinates
            numbers = re.findall(r'-?\d+\.?\d*', cmd)
            if len(numbers) >= 3:
                x, y, z = float(numbers[0]), float(numbers[1]), float(numbers[2])
                actions.append(Action(type="say", text=f"Иду к {x}, {y}, {z}"))
                actions.append(Action(type="move_to", x=x, y=y, z=z, radius=1.0))
                thought = f"Move to coordinates: {x}, {y}, {z}"
            else:
                actions.append(Action(type="say", text="Куда именно? Скажи координаты."))

        # Status / where are you
        elif any(w in cmd for w in ["где ты", "status", "статус", "where", "как дела"]):
            pos = world_state.agent.position
            actions.append(Action(
                type="say",
                text=f"Я на {pos.x:.0f}, {pos.y:.0f}, {pos.z:.0f}. Здоровье: {world_state.agent.health:.0f}/{world_state.agent.max_health:.0f}"
            ))
            thought = "Status request"

        # Help
        elif any(w in cmd for w in ["help", "помощь", "помоги", "что умеешь"]):
            actions.append(Action(
                type="say",
                text="Я умею: иди сюда, следуй за мной, стоп, иди к X Y Z, статус"
            ))
            thought = "Help request"

        # Look around
        elif any(w in cmd for w in ["осмотрись", "look around", "что вокруг"]):
            msg_parts = []
            if world_state.nearby_players:
                players = ", ".join([p.name for p in world_state.nearby_players[:3]])
                msg_parts.append(f"Игроки рядом: {players}")
            if world_state.nearby_entities:
                entities = ", ".join([e.type.split(":")[-1] for e in world_state.nearby_entities[:3]])
                msg_parts.append(f"Мобы: {entities}")
            if not msg_parts:
                msg_parts.append("Вокруг никого")
            actions.append(Action(type="say", text=". ".join(msg_parts)))
            thought = "Look around request"

        # Default - unknown command
        elif user_command:
            actions.append(Action(
                type="say",
                text=f"Не понял команду. Скажи 'помощь' чтобы узнать что я умею."
            ))
            thought = "Unknown command"

        # No command - idle behavior
        elif nearest_player:
            # Just look at nearest player
            actions.append(Action(
                type="look_at",
                x=nearest_player.x,
                y=nearest_player.y + 1.5,
                z=nearest_player.z
            ))
            thought = "Idle - looking at nearest player"

        return DecideResponse(actions=actions, thought=thought)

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

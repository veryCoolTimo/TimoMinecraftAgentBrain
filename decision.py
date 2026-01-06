import json
import logging
import re
from typing import List, Optional, Tuple
from models import Action, WorldState, DecideResponse

logger = logging.getLogger(__name__)


class DecisionEngine:
    def __init__(self, llm_client, config: dict):
        self.llm = llm_client
        self.max_actions = config.get("limits", {}).get("max_actions_per_response", 5)
        self.memory: List[dict] = []
        self.current_goal: Optional[str] = None

    async def decide(self, world_state: WorldState, user_command: str) -> DecideResponse:
        """Make a decision based on world state and command"""

        # Update goal if command provided
        if user_command:
            self.current_goal = user_command

        # Build prompt
        prompt = self.llm.build_prompt(
            world_state.model_dump(),
            user_command,
            self.memory[-10:]  # Last 10 interactions
        )

        logger.debug(f"Prompt: {prompt[:500]}...")

        # Get LLM response
        response_text = await self.llm.generate(prompt)

        if not response_text:
            # Fallback response if LLM fails
            return self._fallback_response(world_state, user_command)

        # Parse response
        actions, thought = self._parse_response(response_text)

        # Store in memory
        self.memory.append({
            "command": user_command,
            "response": thought,
            "actions": [a.model_dump() for a in actions]
        })

        # Trim memory
        if len(self.memory) > 100:
            self.memory = self.memory[-100:]

        return DecideResponse(actions=actions, thought=thought)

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

import httpx
import json
import logging
import os
from typing import Optional
from pathlib import Path

logger = logging.getLogger(__name__)

OPENROUTER_API_URL = "https://openrouter.ai/api/v1/chat/completions"


class LLMClient:
    def __init__(self, config: dict):
        self.provider = config.get("provider", "openrouter")
        self.model = config.get("model", "qwen/qwen-2.5-72b-instruct")
        self.temperature = config.get("temperature", 0.7)
        self.max_tokens = config.get("max_tokens", 800)
        self.connected = False

        # API key from config or environment
        api_key = config.get("api_key", "")
        if api_key.startswith("${") and api_key.endswith("}"):
            env_var = api_key[2:-1]
            self.api_key = os.environ.get(env_var, "")
        else:
            self.api_key = api_key

        # Load system prompt
        prompt_path = Path(__file__).parent / "prompts" / "system.txt"
        if prompt_path.exists():
            self.system_prompt = prompt_path.read_text()
        else:
            self.system_prompt = "You are a helpful Minecraft NPC assistant."

        logger.info(f"LLM Client initialized: provider={self.provider}, model={self.model}")

    async def check_health(self) -> bool:
        """Check if LLM service is available"""
        if self.provider == "openrouter":
            self.connected = bool(self.api_key)
            if not self.api_key:
                logger.warning("OpenRouter API key not set")
            return self.connected
        return False

    async def generate(self, prompt: str) -> Optional[str]:
        """Generate response from LLM"""
        if not self.api_key:
            logger.error("No API key configured")
            return None

        try:
            async with httpx.AsyncClient(timeout=60.0) as client:
                if self.provider == "openrouter":
                    return await self._openrouter_generate(client, prompt)
                else:
                    logger.error(f"Unknown provider: {self.provider}")
                    return None
        except Exception as e:
            logger.error(f"LLM generation failed: {e}")
            return None

    async def _openrouter_generate(self, client: httpx.AsyncClient, prompt: str) -> Optional[str]:
        """Generate using OpenRouter API"""
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/timoagent",
            "X-Title": "TimoAgent Minecraft NPC"
        }

        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": prompt}
            ],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "response_format": {"type": "json_object"}
        }

        logger.debug(f"Sending request to OpenRouter, model: {self.model}")

        response = await client.post(
            OPENROUTER_API_URL,
            headers=headers,
            json=payload
        )

        if response.status_code == 200:
            data = response.json()
            if "choices" in data and len(data["choices"]) > 0:
                content = data["choices"][0].get("message", {}).get("content", "")
                logger.debug(f"OpenRouter response: {content[:200]}...")
                return content
            else:
                logger.error(f"Unexpected response format: {data}")
                return None
        else:
            logger.error(f"OpenRouter returned {response.status_code}: {response.text}")
            return None

    def build_prompt(self, world_state: dict, user_command: str, history: list = None, mode_addition: str = "", saved_locations: dict = None, learning_context: str = "") -> str:
        """Build prompt from world state and command"""
        parts = []

        # World state summary
        agent = world_state.get("agent", {})
        pos = agent.get("position", {})

        parts.append("## Текущая ситуация")
        parts.append(f"Позиция: x={pos.get('x', 0):.1f}, y={pos.get('y', 0):.1f}, z={pos.get('z', 0):.1f}")
        parts.append(f"Здоровье: {agent.get('health', 20):.0f}/{agent.get('max_health', 20):.0f}")
        parts.append(f"Голод: {agent.get('food', 20)}/20")
        parts.append(f"Состояние: {agent.get('state', 'IDLE')}")

        # Held item
        held = agent.get("held_item", "empty")
        if held != "empty":
            parts.append(f"В руке: {held}")

        # Inventory summary
        inventory = agent.get("inventory", [])
        if inventory:
            items = [f"{i.get('item', '?')}x{i.get('count', 1)}" for i in inventory[:5]]
            parts.append(f"Инвентарь: {', '.join(items)}")

        # Nearby players
        players = world_state.get("nearby_players", [])
        if players:
            parts.append("\n## Игроки рядом")
            for p in players[:5]:
                parts.append(f"- {p.get('name')}: {p.get('distance', 0):.1f} блоков")

        # Nearby entities
        entities = world_state.get("nearby_entities", [])
        if entities:
            parts.append("\n## Существа рядом")
            for e in entities[:5]:
                etype = e.get("type", "unknown").split(":")[-1]
                parts.append(f"- {etype}: {e.get('distance', 0):.1f} блоков")

        # Nearby items on ground
        items = world_state.get("nearby_items", [])
        if items:
            parts.append("\n## Предметы на земле")
            for i in items[:5]:
                parts.append(f"- {i.get('item', '?')} x{i.get('count', 1)}: {i.get('distance', 0):.1f} блоков")

        # Important blocks
        blocks = world_state.get("nearby_blocks", {})
        important = blocks.get("important", [])
        if important:
            parts.append("\n## Важные блоки рядом")
            for b in important[:5]:
                btype = b.get("block", "?").split(":")[-1]
                parts.append(f"- {btype} на {b.get('x')}, {b.get('y')}, {b.get('z')}")

        # Nearby chests (IMPORTANT for take_from_chest and put_in_chest actions)
        chests = world_state.get("nearby_chests", [])
        if chests:
            parts.append("\n## Сундуки рядом (nearby_chests)")
            for c in chests[:10]:
                x, y, z = c.get('x'), c.get('y'), c.get('z')
                ctype = c.get('type', 'chest').split(":")[-1]
                contents = c.get('contents', [])
                if contents:
                    items_str = ", ".join([f"{i.get('item', '?')}x{i.get('count', 1)}" for i in contents[:5]])
                    parts.append(f"- {ctype} на x={x}, y={y}, z={z}: [{items_str}]")
                else:
                    parts.append(f"- {ctype} на x={x}, y={y}, z={z}: [пустой]")

        # Saved locations
        if saved_locations:
            parts.append("\n## Сохранённые места")
            for name, loc in saved_locations.items():
                parts.append(f"- '{name}': x={loc.x:.0f}, y={loc.y:.0f}, z={loc.z:.0f}")

        # Current goal
        goal = agent.get("goal")
        if goal:
            parts.append(f"\n## Текущая цель\n{goal}")

        # Mode-specific additions
        if mode_addition:
            parts.append(mode_addition)

        # Learning context (what agent has learned)
        if learning_context:
            parts.append(f"\n## Из опыта\n{learning_context}")

        # Recent history
        if history and len(history) > 0:
            parts.append("\n## Недавняя история")
            for h in history[-3:]:
                cmd = h.get("command", "")
                if cmd:
                    parts.append(f"- Команда: {cmd}")
                    parts.append(f"  Ответ: {h.get('response', '?')}")

        # User command
        if user_command:
            parts.append(f"\n## Команда игрока\n{user_command}")
        else:
            parts.append("\n## Ситуация\nНет активной команды. Реши что делать исходя из обстановки.")

        parts.append("\n## Твой ответ (только JSON)")

        return "\n".join(parts)

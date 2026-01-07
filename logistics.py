"""
Logistics module for TimoAgent
Handles chest tags, auto-unload, and inventory management
"""

import json
import logging
from pathlib import Path
from typing import Optional, List, Dict
from dataclasses import dataclass, field, asdict
from models import ChestTag, LogisticsConfig, Action

logger = logging.getLogger(__name__)

DATA_FILE = Path(__file__).parent / "data" / "logistics.json"


# Item categories for auto-sorting
ITEM_CATEGORIES = {
    "руда": ["iron_ore", "gold_ore", "diamond_ore", "coal_ore", "copper_ore",
             "raw_iron", "raw_gold", "raw_copper", "diamond", "emerald", "lapis_lazuli", "redstone"],
    "слитки": ["iron_ingot", "gold_ingot", "copper_ingot", "netherite_ingot"],
    "еда": ["bread", "cooked_beef", "cooked_porkchop", "cooked_chicken", "cooked_mutton",
            "apple", "golden_apple", "carrot", "potato", "baked_potato", "melon_slice"],
    "инструменты": ["pickaxe", "axe", "shovel", "hoe", "sword", "bow", "crossbow", "shield"],
    "дерево": ["oak_log", "birch_log", "spruce_log", "jungle_log", "acacia_log", "dark_oak_log",
               "oak_planks", "birch_planks", "spruce_planks", "stick"],
    "камень": ["cobblestone", "stone", "granite", "diorite", "andesite", "deepslate"],
    "мусор": ["dirt", "gravel", "sand", "netherrack", "cobbled_deepslate"],
}


class LogisticsSystem:
    """Manages chest tags and logistics"""

    def __init__(self):
        self.tagged_chests: Dict[str, ChestTag] = {}  # "x,y,z" -> ChestTag
        self.config = LogisticsConfig()
        self._load()

    def _chest_key(self, x: int, y: int, z: int) -> str:
        return f"{x},{y},{z}"

    def _load(self):
        """Load logistics data from file"""
        if DATA_FILE.exists():
            try:
                with open(DATA_FILE) as f:
                    raw = json.load(f)

                for key, chest_data in raw.get("chests", {}).items():
                    self.tagged_chests[key] = ChestTag(**chest_data)

                config_data = raw.get("config", {})
                if config_data:
                    self.config = LogisticsConfig(**config_data)

                logger.info(f"Loaded logistics: {len(self.tagged_chests)} tagged chests")
            except Exception as e:
                logger.error(f"Failed to load logistics data: {e}")

    def _save(self):
        """Save logistics data to file"""
        try:
            DATA_FILE.parent.mkdir(parents=True, exist_ok=True)

            data = {
                "chests": {k: v.model_dump() for k, v in self.tagged_chests.items()},
                "config": self.config.model_dump()
            }

            with open(DATA_FILE, "w") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)

        except Exception as e:
            logger.error(f"Failed to save logistics data: {e}")

    def tag_chest(self, x: int, y: int, z: int, tag: str, auto_deposit: bool = False) -> ChestTag:
        """Tag a chest with a purpose"""
        key = self._chest_key(x, y, z)

        # Determine items filter based on tag
        items_filter = ITEM_CATEGORIES.get(tag.lower(), [])

        chest = ChestTag(
            x=x, y=y, z=z,
            tag=tag,
            auto_deposit=auto_deposit,
            items_filter=items_filter
        )

        self.tagged_chests[key] = chest
        self._save()

        logger.info(f"Tagged chest at {x},{y},{z} as '{tag}'")
        return chest

    def untag_chest(self, x: int, y: int, z: int) -> bool:
        """Remove tag from a chest"""
        key = self._chest_key(x, y, z)
        if key in self.tagged_chests:
            del self.tagged_chests[key]
            self._save()
            return True
        return False

    def get_chest_by_tag(self, tag: str) -> Optional[ChestTag]:
        """Find a chest by tag"""
        tag_lower = tag.lower()
        for chest in self.tagged_chests.values():
            if chest.tag.lower() == tag_lower:
                return chest
        return None

    def get_chests_by_tag(self, tag: str) -> List[ChestTag]:
        """Find all chests with a tag"""
        tag_lower = tag.lower()
        return [c for c in self.tagged_chests.values() if c.tag.lower() == tag_lower]

    def list_tags(self) -> Dict[str, List[ChestTag]]:
        """Get all tags with their chests"""
        result: Dict[str, List[ChestTag]] = {}
        for chest in self.tagged_chests.values():
            if chest.tag not in result:
                result[chest.tag] = []
            result[chest.tag].append(chest)
        return result

    def find_chest_for_item(self, item: str) -> Optional[ChestTag]:
        """Find the best chest to store an item"""
        item_lower = item.lower()

        candidates = []
        for chest in self.tagged_chests.values():
            if not chest.auto_deposit:
                continue

            # Check if item matches filter
            if chest.items_filter:
                if any(f in item_lower for f in chest.items_filter):
                    candidates.append(chest)
            else:
                # Empty filter = accepts all
                candidates.append(chest)

        if not candidates:
            return None

        # Return highest priority
        candidates.sort(key=lambda c: c.priority, reverse=True)
        return candidates[0]

    def get_category_for_item(self, item: str) -> Optional[str]:
        """Determine which category an item belongs to"""
        item_lower = item.lower()
        for category, items in ITEM_CATEGORIES.items():
            if any(i in item_lower for i in items):
                return category
        return None

    def should_auto_unload(self, inventory_slots_used: int) -> bool:
        """Check if inventory is full enough to trigger auto-unload"""
        if not self.config.auto_unload_enabled:
            return False
        return inventory_slots_used >= self.config.auto_unload_threshold

    def should_auto_eat(self, food_level: int) -> bool:
        """Check if food level is low enough to trigger auto-eat"""
        if not self.config.auto_eat_enabled:
            return False
        return food_level <= self.config.auto_eat_threshold

    def generate_unload_actions(self, inventory: list, current_pos: dict) -> List[Action]:
        """Generate actions to unload inventory to tagged chests"""
        actions = []

        # Group items by destination chest
        items_by_chest: Dict[str, List[dict]] = {}

        for inv_item in inventory:
            item_name = inv_item.get("item", "")
            chest = self.find_chest_for_item(item_name)

            if chest:
                key = self._chest_key(chest.x, chest.y, chest.z)
                if key not in items_by_chest:
                    items_by_chest[key] = []
                items_by_chest[key].append(inv_item)

        # Generate actions for each chest
        for chest_key, items in items_by_chest.items():
            chest = self.tagged_chests[chest_key]

            # Move to chest
            actions.append(Action(
                type="move_to",
                x=float(chest.x),
                y=float(chest.y),
                z=float(chest.z)
            ))

            # Deposit each item
            for item in items:
                actions.append(Action(
                    type="put_in_chest",
                    x=float(chest.x),
                    y=float(chest.y),
                    z=float(chest.z),
                    item=item.get("item"),
                    count=item.get("count", 1)
                ))

        return actions

    def get_logistics_context(self) -> str:
        """Get logistics context for LLM"""
        if not self.tagged_chests:
            return ""

        parts = ["Помеченные сундуки:"]
        tags = self.list_tags()

        for tag, chests in tags.items():
            coords = [f"({c.x},{c.y},{c.z})" for c in chests]
            parts.append(f"- {tag}: {', '.join(coords)}")

        return "\n".join(parts)

"""
Learning module for TimoAgent
Tracks patterns, successful strategies, and owner preferences
"""

import json
import logging
from pathlib import Path
from typing import Optional, List, Dict
from dataclasses import dataclass, field, asdict
from datetime import datetime

logger = logging.getLogger(__name__)

DATA_FILE = Path(__file__).parent / "data" / "learning.json"


@dataclass
class LearnedPattern:
    """A learned pattern from experience"""
    pattern_type: str  # "command", "situation", "preference"
    trigger: str  # What triggers this pattern
    response: str  # What to do
    success_count: int = 0
    fail_count: int = 0
    last_used: str = ""

    @property
    def confidence(self) -> float:
        total = self.success_count + self.fail_count
        if total == 0:
            return 0.5
        return self.success_count / total


@dataclass
class OwnerPreference:
    """Owner's learned preference"""
    category: str  # "item", "place", "action"
    name: str
    frequency: int = 0  # How often mentioned/used
    last_mentioned: str = ""


@dataclass
class LearningData:
    """All learned data"""
    patterns: List[LearnedPattern] = field(default_factory=list)
    preferences: List[OwnerPreference] = field(default_factory=list)
    command_history: Dict[str, int] = field(default_factory=dict)  # command -> count
    successful_actions: List[str] = field(default_factory=list)  # Last 20 successful
    failed_actions: List[str] = field(default_factory=list)  # Last 10 failed


class LearningSystem:
    """Manages learning and pattern recognition"""

    def __init__(self):
        self.data = LearningData()
        self._load()

    def _load(self):
        """Load learning data from file"""
        if DATA_FILE.exists():
            try:
                with open(DATA_FILE) as f:
                    raw = json.load(f)

                self.data.patterns = [
                    LearnedPattern(**p) for p in raw.get("patterns", [])
                ]
                self.data.preferences = [
                    OwnerPreference(**p) for p in raw.get("preferences", [])
                ]
                self.data.command_history = raw.get("command_history", {})
                self.data.successful_actions = raw.get("successful_actions", [])
                self.data.failed_actions = raw.get("failed_actions", [])

                logger.info(f"Loaded learning data: {len(self.data.patterns)} patterns, {len(self.data.preferences)} preferences")
            except Exception as e:
                logger.error(f"Failed to load learning data: {e}")

    def _save(self):
        """Save learning data to file"""
        try:
            DATA_FILE.parent.mkdir(parents=True, exist_ok=True)

            data = {
                "patterns": [asdict(p) for p in self.data.patterns],
                "preferences": [asdict(p) for p in self.data.preferences],
                "command_history": self.data.command_history,
                "successful_actions": self.data.successful_actions,
                "failed_actions": self.data.failed_actions
            }

            with open(DATA_FILE, "w") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)

        except Exception as e:
            logger.error(f"Failed to save learning data: {e}")

    def record_command(self, command: str, player: str):
        """Record a command for frequency analysis"""
        if not command:
            return

        # Normalize command
        cmd = command.lower().strip()

        # Track frequency
        self.data.command_history[cmd] = self.data.command_history.get(cmd, 0) + 1

        # Extract potential preferences
        self._extract_preferences(cmd, player)

        self._save()

    def record_success(self, command: str, action_type: str, context: str = ""):
        """Record a successful action"""
        entry = f"{action_type}:{command[:50]}"

        self.data.successful_actions.append(entry)
        if len(self.data.successful_actions) > 20:
            self.data.successful_actions = self.data.successful_actions[-20:]

        # Update pattern if exists
        for pattern in self.data.patterns:
            if pattern.trigger.lower() in command.lower():
                pattern.success_count += 1
                pattern.last_used = datetime.now().isoformat()

        self._save()

    def record_failure(self, command: str, action_type: str, reason: str = ""):
        """Record a failed action"""
        entry = f"{action_type}:{command[:30]}:{reason[:30]}"

        self.data.failed_actions.append(entry)
        if len(self.data.failed_actions) > 10:
            self.data.failed_actions = self.data.failed_actions[-10:]

        # Update pattern if exists
        for pattern in self.data.patterns:
            if pattern.trigger.lower() in command.lower():
                pattern.fail_count += 1

        self._save()

    def add_pattern(self, pattern_type: str, trigger: str, response: str):
        """Add a new learned pattern"""
        # Check if pattern exists
        for p in self.data.patterns:
            if p.trigger.lower() == trigger.lower():
                p.response = response
                p.success_count += 1
                self._save()
                return

        # Add new pattern
        self.data.patterns.append(LearnedPattern(
            pattern_type=pattern_type,
            trigger=trigger,
            response=response,
            last_used=datetime.now().isoformat()
        ))

        # Keep only top 50 patterns
        if len(self.data.patterns) > 50:
            # Sort by confidence and frequency
            self.data.patterns.sort(
                key=lambda p: p.confidence * (p.success_count + 1),
                reverse=True
            )
            self.data.patterns = self.data.patterns[:50]

        self._save()
        logger.info(f"Learned new pattern: {trigger} -> {response}")

    def _extract_preferences(self, command: str, player: str):
        """Extract potential preferences from command"""
        # Common items
        items = ["алмаз", "железо", "золото", "diamond", "iron", "gold",
                 "меч", "кирка", "sword", "pickaxe"]

        for item in items:
            if item in command:
                self._update_preference("item", item, player)

        # Places mentioned
        places = ["база", "дом", "шахта", "ферма", "base", "home", "mine", "farm"]
        for place in places:
            if place in command:
                self._update_preference("place", place, player)

    def _update_preference(self, category: str, name: str, player: str):
        """Update or add a preference"""
        for pref in self.data.preferences:
            if pref.category == category and pref.name == name:
                pref.frequency += 1
                pref.last_mentioned = datetime.now().isoformat()
                return

        self.data.preferences.append(OwnerPreference(
            category=category,
            name=name,
            frequency=1,
            last_mentioned=datetime.now().isoformat()
        ))

    def get_relevant_patterns(self, command: str, limit: int = 3) -> List[LearnedPattern]:
        """Get patterns relevant to current command"""
        if not command:
            return []

        cmd = command.lower()
        relevant = []

        for pattern in self.data.patterns:
            if pattern.trigger.lower() in cmd or cmd in pattern.trigger.lower():
                if pattern.confidence > 0.3:  # Only confident patterns
                    relevant.append(pattern)

        # Sort by confidence
        relevant.sort(key=lambda p: p.confidence, reverse=True)
        return relevant[:limit]

    def get_top_preferences(self, category: str = None, limit: int = 5) -> List[OwnerPreference]:
        """Get top preferences by frequency"""
        prefs = self.data.preferences
        if category:
            prefs = [p for p in prefs if p.category == category]

        prefs.sort(key=lambda p: p.frequency, reverse=True)
        return prefs[:limit]

    def get_common_commands(self, limit: int = 5) -> List[tuple]:
        """Get most common commands"""
        sorted_cmds = sorted(
            self.data.command_history.items(),
            key=lambda x: x[1],
            reverse=True
        )
        return sorted_cmds[:limit]

    def get_learning_context(self) -> str:
        """Get learning context for LLM prompt"""
        parts = []

        # Top preferences
        top_items = self.get_top_preferences("item", 3)
        if top_items:
            items_str = ", ".join([p.name for p in top_items])
            parts.append(f"Хозяин часто просит: {items_str}")

        # Common commands
        common = self.get_common_commands(3)
        if common:
            cmds_str = ", ".join([f"'{c[0]}'" for c in common])
            parts.append(f"Частые команды: {cmds_str}")

        # Recent failures to avoid
        if self.data.failed_actions:
            parts.append(f"Недавние неудачи: {len(self.data.failed_actions)}")

        return "\n".join(parts) if parts else ""

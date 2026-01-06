"""
Goal Manager - handles goal hierarchy and error resilience
"""
import logging
import time
import uuid
from typing import List, Optional, Tuple
from models import (
    Goal, Task, Subtask, GoalStatus, GoalStack,
    StuckDetection, Action, WorldState
)

logger = logging.getLogger(__name__)


class GoalManager:
    """Manages goal hierarchy: Goal → Task → Subtask → Actions"""

    def __init__(self):
        self.goal_stack = GoalStack()
        self.stuck_detection = StuckDetection()
        self.paused_goals: List[Goal] = []

    def create_goal(self, command: str, description: str, created_by: str = None, priority: int = 0) -> Goal:
        """Create a new goal from a command"""
        goal = Goal(
            id=str(uuid.uuid4())[:8],
            description=description,
            command=command,
            created_at=time.time(),
            created_by=created_by,
            priority=priority,
            status=GoalStatus.PENDING
        )
        return goal

    def add_goal(self, goal: Goal):
        """Add a goal to the stack"""
        # Insert based on priority (higher priority first)
        inserted = False
        for i, existing in enumerate(self.goal_stack.goals):
            if goal.priority > existing.priority:
                self.goal_stack.goals.insert(i, goal)
                inserted = True
                break
        if not inserted:
            self.goal_stack.goals.append(goal)

        # If no active goal, activate this one
        if not self.goal_stack.active_goal_id:
            self.goal_stack.active_goal_id = goal.id
            goal.status = GoalStatus.IN_PROGRESS

        logger.info(f"Goal added: {goal.description} (id={goal.id}, priority={goal.priority})")

    def add_task_to_goal(self, goal_id: str, description: str, timeout: float = None) -> Optional[Task]:
        """Add a task to a goal"""
        goal = self.get_goal(goal_id)
        if not goal:
            return None

        task = Task(
            id=str(uuid.uuid4())[:8],
            description=description,
            timeout_seconds=timeout
        )
        goal.tasks.append(task)
        logger.info(f"Task added to goal {goal_id}: {description}")
        return task

    def add_subtask(self, goal_id: str, task_index: int, description: str, actions: List[Action]) -> Optional[Subtask]:
        """Add a subtask to a task"""
        goal = self.get_goal(goal_id)
        if not goal or task_index >= len(goal.tasks):
            return None

        subtask = Subtask(
            id=str(uuid.uuid4())[:8],
            description=description,
            actions=actions
        )
        goal.tasks[task_index].subtasks.append(subtask)
        return subtask

    def get_goal(self, goal_id: str) -> Optional[Goal]:
        """Get a goal by ID"""
        for goal in self.goal_stack.goals:
            if goal.id == goal_id:
                return goal
        for goal in self.paused_goals:
            if goal.id == goal_id:
                return goal
        return None

    def get_active_goal(self) -> Optional[Goal]:
        """Get the currently active goal"""
        if not self.goal_stack.active_goal_id:
            return None
        return self.get_goal(self.goal_stack.active_goal_id)

    def get_current_task(self) -> Optional[Task]:
        """Get the current task of the active goal"""
        goal = self.get_active_goal()
        if not goal or goal.current_task_index >= len(goal.tasks):
            return None
        return goal.tasks[goal.current_task_index]

    def get_current_subtask(self) -> Optional[Subtask]:
        """Get the current subtask"""
        task = self.get_current_task()
        if not task or task.current_subtask_index >= len(task.subtasks):
            return None
        return task.subtasks[task.current_subtask_index]

    def get_status_report(self) -> str:
        """Get a human-readable status report"""
        goal = self.get_active_goal()
        if not goal:
            return "Нет активной цели"

        task = self.get_current_task()
        subtask = self.get_current_subtask()

        parts = [f"Цель: {goal.description}"]
        if task:
            parts.append(f"Задача: {task.description}")
        if subtask:
            parts.append(f"Шаг: {subtask.description}")

        # Add progress info
        if goal.tasks:
            parts.append(f"Прогресс: задача {goal.current_task_index + 1}/{len(goal.tasks)}")

        return " | ".join(parts)

    def pause_goal(self, goal_id: str = None) -> bool:
        """Pause a goal (or active goal if not specified)"""
        if not goal_id:
            goal_id = self.goal_stack.active_goal_id
        if not goal_id:
            return False

        goal = self.get_goal(goal_id)
        if not goal:
            return False

        goal.status = GoalStatus.PAUSED

        # Move to paused list if it was active
        if goal_id == self.goal_stack.active_goal_id:
            self.goal_stack.goals.remove(goal)
            self.paused_goals.append(goal)
            self.goal_stack.active_goal_id = None

            # Activate next goal if available
            if self.goal_stack.goals:
                self.goal_stack.active_goal_id = self.goal_stack.goals[0].id
                self.goal_stack.goals[0].status = GoalStatus.IN_PROGRESS

        logger.info(f"Goal paused: {goal.description}")
        return True

    def resume_goal(self, goal_id: str) -> bool:
        """Resume a paused goal"""
        goal = None
        for g in self.paused_goals:
            if g.id == goal_id:
                goal = g
                break

        if not goal:
            return False

        self.paused_goals.remove(goal)
        goal.status = GoalStatus.IN_PROGRESS

        # Insert at front (highest priority for resumed goals)
        self.goal_stack.goals.insert(0, goal)

        # Pause current active goal
        if self.goal_stack.active_goal_id and self.goal_stack.active_goal_id != goal_id:
            self.pause_goal(self.goal_stack.active_goal_id)

        self.goal_stack.active_goal_id = goal.id
        logger.info(f"Goal resumed: {goal.description}")
        return True

    def complete_subtask(self, success: bool = True, error: str = None):
        """Mark current subtask as complete and advance"""
        subtask = self.get_current_subtask()
        task = self.get_current_task()
        goal = self.get_active_goal()

        if not subtask or not task or not goal:
            return

        if success:
            subtask.status = GoalStatus.COMPLETED
            task.current_subtask_index += 1
            logger.info(f"Subtask completed: {subtask.description}")

            # Check if task is complete
            if task.current_subtask_index >= len(task.subtasks):
                self._complete_task(task, goal)
        else:
            subtask.attempts += 1
            subtask.last_error = error

            if subtask.attempts >= subtask.max_attempts:
                subtask.status = GoalStatus.FAILED
                logger.warning(f"Subtask failed after {subtask.attempts} attempts: {subtask.description}")
                self._handle_subtask_failure(subtask, task, goal)
            else:
                logger.info(f"Subtask attempt {subtask.attempts}/{subtask.max_attempts} failed: {error}")

    def _complete_task(self, task: Task, goal: Goal):
        """Mark task as complete and advance to next"""
        task.status = GoalStatus.COMPLETED
        goal.current_task_index += 1
        logger.info(f"Task completed: {task.description}")

        # Check if goal is complete
        if goal.current_task_index >= len(goal.tasks):
            self._complete_goal(goal)

    def _complete_goal(self, goal: Goal):
        """Mark goal as complete"""
        goal.status = GoalStatus.COMPLETED
        logger.info(f"Goal completed: {goal.description}")

        # Remove from stack and activate next
        if goal in self.goal_stack.goals:
            self.goal_stack.goals.remove(goal)

        self.goal_stack.active_goal_id = None
        if self.goal_stack.goals:
            self.goal_stack.active_goal_id = self.goal_stack.goals[0].id
            self.goal_stack.goals[0].status = GoalStatus.IN_PROGRESS

    def _handle_subtask_failure(self, subtask: Subtask, task: Task, goal: Goal):
        """Handle when a subtask fails completely"""
        task.status = GoalStatus.FAILED
        goal.status = GoalStatus.FAILED
        logger.warning(f"Goal failed due to subtask failure: {goal.description}")

        # Could implement retry logic here or ask for help

    # === Stuck Detection ===

    def update_position(self, world_state: WorldState) -> bool:
        """Update position tracking and check if stuck. Returns True if stuck."""
        pos = world_state.agent.position

        # Check if position changed
        moved = (
            abs(pos.x - self.stuck_detection.last_position_x) > 0.5 or
            abs(pos.y - self.stuck_detection.last_position_y) > 0.5 or
            abs(pos.z - self.stuck_detection.last_position_z) > 0.5
        )

        if moved:
            self.stuck_detection.stuck_ticks = 0
            self.stuck_detection.last_position_x = pos.x
            self.stuck_detection.last_position_y = pos.y
            self.stuck_detection.last_position_z = pos.z
        else:
            self.stuck_detection.stuck_ticks += 1

        is_stuck = self.stuck_detection.stuck_ticks >= self.stuck_detection.stuck_threshold

        if is_stuck:
            logger.warning(f"Agent appears stuck at {pos.x:.1f}, {pos.y:.1f}, {pos.z:.1f}")

        return is_stuck

    def check_action_timeout(self) -> bool:
        """Check if current action has timed out"""
        if self.stuck_detection.last_action_time == 0:
            return False

        elapsed = time.time() - self.stuck_detection.last_action_time
        return elapsed > self.stuck_detection.action_timeout_seconds

    def start_action(self):
        """Mark that an action has started"""
        self.stuck_detection.last_action_time = time.time()
        self.stuck_detection.stuck_ticks = 0

    def check_task_timeout(self) -> bool:
        """Check if current task has timed out"""
        task = self.get_current_task()
        if not task or not task.timeout_seconds or not task.started_at:
            return False

        elapsed = time.time() - task.started_at
        return elapsed > task.timeout_seconds

    def get_retry_suggestion(self, subtask: Subtask) -> Optional[str]:
        """Get a suggestion for retrying a failed subtask differently"""
        # Simple retry suggestions based on common failures
        error = subtask.last_error or ""

        if "path" in error.lower() or "reach" in error.lower():
            return "Попробовать другой путь или подойти ближе"
        if "inventory" in error.lower() or "full" in error.lower():
            return "Освободить место в инвентаре"
        if "tool" in error.lower() or "item" in error.lower():
            return "Найти нужный инструмент"
        if "enemy" in error.lower() or "mob" in error.lower():
            return "Устранить угрозу сначала"

        return "Попробовать ещё раз"

    # === Serialization ===

    def get_goals_summary(self) -> dict:
        """Get a summary of all goals for API"""
        return {
            "active_goal_id": self.goal_stack.active_goal_id,
            "goals": [
                {
                    "id": g.id,
                    "description": g.description,
                    "status": g.status.value,
                    "tasks_count": len(g.tasks),
                    "current_task": g.current_task_index,
                    "priority": g.priority
                }
                for g in self.goal_stack.goals
            ],
            "paused_goals": [
                {
                    "id": g.id,
                    "description": g.description,
                    "status": g.status.value
                }
                for g in self.paused_goals
            ]
        }

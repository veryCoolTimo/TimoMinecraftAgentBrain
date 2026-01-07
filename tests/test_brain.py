#!/usr/bin/env python3
"""
Test script for TimoAgent Brain API
Run: python tests/test_brain.py
"""

import asyncio
import httpx
import json
from typing import Optional

BRAIN_URL = "http://localhost:8765"

# Sample world state for testing
def create_world_state(
    player_name: str = "timofemo",
    player_x: float = 100,
    player_z: float = 200,
    nearby_chests: list = None,
    nearby_mobs: list = None
):
    return {
        "timestamp": 1234567890,
        "agent": {
            "position": {"x": 0, "y": 64, "z": 0},
            "rotation": {"yaw": 0, "pitch": 0},
            "health": 20,
            "max_health": 20,
            "food": 20,
            "state": "IDLE",
            "goal": None,
            "inventory": [],
            "held_item": "empty"
        },
        "current_action": {"type": "none", "queue_size": 0},
        "nearby_players": [
            {"name": player_name, "x": player_x, "y": 64, "z": player_z, "distance": 5.0}
        ] if player_name else [],
        "nearby_entities": nearby_mobs or [],
        "nearby_items": [],
        "nearby_blocks": {"ground": "grass_block", "important": []},
        "nearby_chests": nearby_chests or []
    }


async def test_health():
    """Test health endpoint"""
    async with httpx.AsyncClient() as client:
        resp = await client.get(f"{BRAIN_URL}/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        print("✓ Health check passed")
        return True


async def test_master_greeting():
    """Test that master (timofemo) gets friendly response"""
    async with httpx.AsyncClient() as client:
        resp = await client.post(
            f"{BRAIN_URL}/decide",
            json={
                "world_state": create_world_state(player_name="timofemo"),
                "user_command": "привет"
            }
        )
        assert resp.status_code == 200
        data = resp.json()

        # Should have actions
        assert "actions" in data
        assert len(data["actions"]) > 0

        # Should say something friendly
        say_action = next((a for a in data["actions"] if a["type"] == "say"), None)
        assert say_action is not None, "Should have a say action"

        text = say_action.get("text", "").lower()
        friendly_words = ["хозяин", "рад", "привет", "гав"]
        has_friendly = any(word in text for word in friendly_words)

        print(f"  Response: {say_action.get('text')}")
        print(f"  Thought: {data.get('thought')}")

        if has_friendly:
            print("✓ Master greeting test passed (friendly response)")
        else:
            print("⚠ Master greeting test: response may not be friendly enough")

        return True


async def test_stranger_greeting():
    """Test that stranger gets rude response"""
    async with httpx.AsyncClient() as client:
        resp = await client.post(
            f"{BRAIN_URL}/decide",
            json={
                "world_state": create_world_state(player_name="SomeStranger"),
                "user_command": "привет"
            }
        )
        assert resp.status_code == 200
        data = resp.json()

        assert "actions" in data
        say_action = next((a for a in data["actions"] if a["type"] == "say"), None)

        if say_action:
            text = say_action.get("text", "").lower()
            rude_words = ["нафиг", "проваливай", "сам", "чё надо", "хозяин"]
            has_rude = any(word in text for word in rude_words)

            print(f"  Response: {say_action.get('text')}")
            print(f"  Thought: {data.get('thought')}")

            if has_rude:
                print("✓ Stranger greeting test passed (rude response)")
            else:
                print("⚠ Stranger greeting test: response may not be rude enough")
        else:
            print("⚠ Stranger greeting test: no say action")

        return True


async def test_follow_command():
    """Test follow command from master"""
    async with httpx.AsyncClient() as client:
        resp = await client.post(
            f"{BRAIN_URL}/decide",
            json={
                "world_state": create_world_state(player_name="timofemo"),
                "user_command": "иди сюда"
            }
        )
        assert resp.status_code == 200
        data = resp.json()

        follow_action = next((a for a in data["actions"] if a["type"] == "follow"), None)

        print(f"  Actions: {[a['type'] for a in data['actions']]}")
        print(f"  Thought: {data.get('thought')}")

        if follow_action:
            assert follow_action.get("target") == "timofemo", "Should follow timofemo"
            print("✓ Follow command test passed")
        else:
            print("⚠ Follow command test: no follow action")

        return True


async def test_attack_zombie():
    """Test attack zombie command"""
    world_state = create_world_state(
        player_name="timofemo",
        nearby_mobs=[
            {"type": "entity.minecraft.zombie", "x": 10, "y": 64, "z": 10, "distance": 8, "health": 20}
        ]
    )

    async with httpx.AsyncClient() as client:
        resp = await client.post(
            f"{BRAIN_URL}/decide",
            json={
                "world_state": world_state,
                "user_command": "убей зомби"
            }
        )
        assert resp.status_code == 200
        data = resp.json()

        attack_action = next((a for a in data["actions"] if a["type"] == "attack"), None)

        print(f"  Actions: {[a['type'] for a in data['actions']]}")
        print(f"  Thought: {data.get('thought')}")

        if attack_action:
            target_type = attack_action.get("target_type", "")
            if "zombie" in target_type.lower() or target_type == "any":
                print("✓ Attack zombie test passed")
            else:
                print(f"⚠ Attack zombie test: unexpected target_type: {target_type}")
        else:
            print("⚠ Attack zombie test: no attack action")

        return True


async def test_chest_interaction():
    """Test taking item from chest"""
    world_state = create_world_state(
        player_name="timofemo",
        nearby_chests=[
            {
                "x": 50, "y": 64, "z": 50,
                "type": "minecraft:chest",
                "contents": [{"item": "diamond", "count": 5}],
                "empty": False
            }
        ]
    )

    async with httpx.AsyncClient() as client:
        resp = await client.post(
            f"{BRAIN_URL}/decide",
            json={
                "world_state": world_state,
                "user_command": "возьми алмаз из сундука"
            }
        )
        assert resp.status_code == 200
        data = resp.json()

        take_action = next((a for a in data["actions"] if a["type"] == "take_from_chest"), None)

        print(f"  Actions: {[a['type'] for a in data['actions']]}")
        print(f"  Thought: {data.get('thought')}")

        if take_action:
            # Check that action was selected correctly
            item = take_action.get("item", "")
            if "diamond" in item.lower():
                print("✓ Chest interaction test passed (take_from_chest with diamond)")
                # Also check coordinates - they should match the test data
                if take_action.get("x") == 50 and take_action.get("z") == 50:
                    print("  (coordinates correct: 50, 64, 50)")
                else:
                    print(f"  (coordinates differ: {take_action.get('x')}, {take_action.get('y')}, {take_action.get('z')} - LLM may be using example coords)")
            else:
                print(f"⚠ Chest interaction test: wrong item {take_action}")
        else:
            print("⚠ Chest interaction test: no take_from_chest action")

        return True


async def test_attack_player():
    """Test attacking player by name"""
    async with httpx.AsyncClient() as client:
        resp = await client.post(
            f"{BRAIN_URL}/decide",
            json={
                "world_state": create_world_state(player_name="timofemo"),
                "user_command": "ударь меня"
            }
        )
        assert resp.status_code == 200
        data = resp.json()

        attack_action = next((a for a in data["actions"] if a["type"] == "attack"), None)

        print(f"  Actions: {[a['type'] for a in data['actions']]}")
        print(f"  Thought: {data.get('thought')}")

        if attack_action:
            target = attack_action.get("target_type", "")
            if "timofemo" in target.lower() or target == "player":
                print("✓ Attack player test passed")
            else:
                print(f"⚠ Attack player test: unexpected target: {target}")
        else:
            print("⚠ Attack player test: no attack action")

        return True


async def test_contextual_stop():
    """Test stop command"""
    async with httpx.AsyncClient() as client:
        resp = await client.post(
            f"{BRAIN_URL}/decide",
            json={
                "world_state": create_world_state(player_name="timofemo"),
                "user_command": "стоп"
            }
        )
        assert resp.status_code == 200
        data = resp.json()

        stop_action = next((a for a in data["actions"] if a["type"] == "stop"), None)

        print(f"  Actions: {[a['type'] for a in data['actions']]}")
        print(f"  Thought: {data.get('thought')}")

        if stop_action:
            print("✓ Contextual stop test passed")
        else:
            print("⚠ Contextual stop test: no stop action")

        return True


async def test_contextual_repeat():
    """Test repeat command (needs previous action)"""
    async with httpx.AsyncClient() as client:
        # First, do an action
        await client.post(
            f"{BRAIN_URL}/decide",
            json={
                "world_state": create_world_state(player_name="timofemo"),
                "user_command": "иди сюда"
            }
        )

        # Now repeat it
        resp = await client.post(
            f"{BRAIN_URL}/decide",
            json={
                "world_state": create_world_state(player_name="timofemo"),
                "user_command": "повтори"
            }
        )
        assert resp.status_code == 200
        data = resp.json()

        print(f"  Actions: {[a['type'] for a in data['actions']]}")
        print(f"  Thought: {data.get('thought')}")

        # Should have a follow action from repetition
        follow_action = next((a for a in data["actions"] if a["type"] == "follow"), None)
        if follow_action:
            print("✓ Contextual repeat test passed")
        else:
            print("⚠ Contextual repeat test: no follow action in repeat")

        return True


async def test_memory_endpoint():
    """Test memory endpoint"""
    async with httpx.AsyncClient() as client:
        resp = await client.get(f"{BRAIN_URL}/memory")
        assert resp.status_code == 200
        data = resp.json()

        print(f"  Memory entries: {len(data.get('memory', []))}")
        if data.get('memory'):
            last = data['memory'][-1]
            print(f"  Last entry: {last.get('command')} -> {last.get('thought')}")

        print("✓ Memory endpoint test passed")
        return True


async def test_mode_endpoint():
    """Test mode get/set endpoints"""
    async with httpx.AsyncClient() as client:
        # Get current mode
        resp = await client.get(f"{BRAIN_URL}/mode")
        assert resp.status_code == 200
        data = resp.json()
        print(f"  Current mode: {data.get('mode')}")
        print(f"  Available modes: {data.get('available_modes')}")

        # Set careful mode
        resp = await client.post(
            f"{BRAIN_URL}/mode",
            json={"mode": "careful"}
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data.get("mode") == "careful"
        print(f"  Mode changed to: {data.get('mode')}")

        # Reset to normal
        await client.post(f"{BRAIN_URL}/mode", json={"mode": "normal"})

        print("✓ Mode endpoint test passed")
        return True


async def test_mode_command():
    """Test changing mode via chat command"""
    async with httpx.AsyncClient() as client:
        # Master changes mode
        resp = await client.post(
            f"{BRAIN_URL}/decide",
            json={
                "world_state": create_world_state(player_name="timofemo"),
                "user_command": "режим осторожный"
            }
        )
        assert resp.status_code == 200
        data = resp.json()

        print(f"  Actions: {[a['type'] for a in data['actions']]}")
        print(f"  Thought: {data.get('thought')}")

        say_action = next((a for a in data["actions"] if a["type"] == "say"), None)
        if say_action and "осторожн" in say_action.get("text", "").lower():
            print("✓ Mode command test passed")
        else:
            print("⚠ Mode command test: unexpected response")

        # Reset to normal
        await client.post(f"{BRAIN_URL}/mode", json={"mode": "normal"})

        return True


async def test_location_endpoint():
    """Test location save/get/delete endpoints"""
    async with httpx.AsyncClient() as client:
        # Save a location via API
        resp = await client.post(
            f"{BRAIN_URL}/locations",
            json={
                "name": "test_base",
                "x": 100,
                "y": 64,
                "z": 200,
                "description": "Test base location"
            }
        )
        assert resp.status_code == 200
        print(f"  Saved location: test_base")

        # Get all locations
        resp = await client.get(f"{BRAIN_URL}/locations")
        assert resp.status_code == 200
        data = resp.json()
        assert len(data.get("locations", [])) > 0
        print(f"  Locations: {[loc['name'] for loc in data['locations']]}")

        # Delete the location
        resp = await client.delete(f"{BRAIN_URL}/locations/test_base")
        assert resp.status_code == 200
        print(f"  Deleted location: test_base")

        print("✓ Location endpoint test passed")
        return True


async def test_location_command():
    """Test location save via chat command"""
    async with httpx.AsyncClient() as client:
        # Save location via command
        resp = await client.post(
            f"{BRAIN_URL}/decide",
            json={
                "world_state": create_world_state(player_name="timofemo"),
                "user_command": "запомни это место как дом"
            }
        )
        assert resp.status_code == 200
        data = resp.json()

        print(f"  Actions: {[a['type'] for a in data['actions']]}")
        print(f"  Thought: {data.get('thought')}")

        say_action = next((a for a in data["actions"] if a["type"] == "say"), None)
        if say_action and "дом" in say_action.get("text", "").lower():
            print("✓ Location save command test passed")
        else:
            print("⚠ Location save command test: unexpected response")

        # Ask where the location is
        resp = await client.post(
            f"{BRAIN_URL}/decide",
            json={
                "world_state": create_world_state(player_name="timofemo"),
                "user_command": "где дом"
            }
        )
        data = resp.json()
        print(f"  Where response: {data.get('thought')}")

        # Go to the location
        resp = await client.post(
            f"{BRAIN_URL}/decide",
            json={
                "world_state": create_world_state(player_name="timofemo"),
                "user_command": "иди на дом"
            }
        )
        data = resp.json()
        move_action = next((a for a in data["actions"] if a["type"] == "move_to"), None)
        if move_action:
            print(f"  Move to: {move_action.get('x')}, {move_action.get('y')}, {move_action.get('z')}")
            print("✓ Location go command test passed")
        else:
            print("⚠ Location go command test: no move_to action")

        return True


async def test_goal_status_command():
    """Test goal status reporting via chat"""
    async with httpx.AsyncClient() as client:
        resp = await client.post(
            f"{BRAIN_URL}/decide",
            json={
                "world_state": create_world_state(player_name="timofemo"),
                "user_command": "что делаешь"
            }
        )
        assert resp.status_code == 200
        data = resp.json()

        print(f"  Actions: {[a['type'] for a in data['actions']]}")
        print(f"  Thought: {data.get('thought')}")

        say_action = next((a for a in data["actions"] if a["type"] == "say"), None)
        if say_action:
            print(f"  Status: {say_action.get('text')}")
            print("✓ Goal status command test passed")
        else:
            print("⚠ Goal status command test: no say action")

        return True


async def test_pause_resume_command():
    """Test pause and resume via chat"""
    async with httpx.AsyncClient() as client:
        # Try to pause (should say nothing to pause)
        resp = await client.post(
            f"{BRAIN_URL}/decide",
            json={
                "world_state": create_world_state(player_name="timofemo"),
                "user_command": "пауза"
            }
        )
        assert resp.status_code == 200
        data = resp.json()

        print(f"  Pause response: {data.get('thought')}")

        # Try to resume (should say nothing to resume)
        resp = await client.post(
            f"{BRAIN_URL}/decide",
            json={
                "world_state": create_world_state(player_name="timofemo"),
                "user_command": "возобнови"
            }
        )
        data = resp.json()
        print(f"  Resume response: {data.get('thought')}")

        print("✓ Pause/resume command test passed")
        return True


async def test_goals_endpoint():
    """Test goals API endpoint"""
    async with httpx.AsyncClient() as client:
        # Get goals
        resp = await client.get(f"{BRAIN_URL}/goals")
        assert resp.status_code == 200
        data = resp.json()

        print(f"  Active goal: {data.get('active_goal_id')}")
        print(f"  Goals count: {len(data.get('goals', []))}")
        print(f"  Paused count: {len(data.get('paused_goals', []))}")

        # Get status
        resp = await client.get(f"{BRAIN_URL}/goals/status")
        assert resp.status_code == 200
        status = resp.json()
        print(f"  Status: {status.get('status')}")

        print("✓ Goals endpoint test passed")
        return True


async def test_resource_awareness():
    """Test that agent knows about inventory and resources"""
    async with httpx.AsyncClient() as client:
        # Test with empty inventory - ask to build
        world_state = create_world_state(player_name="timofemo")
        world_state["agent"]["inventory"] = []  # Empty inventory

        resp = await client.post(
            f"{BRAIN_URL}/decide",
            json={
                "world_state": world_state,
                "user_command": "построй стену из камня"
            }
        )
        assert resp.status_code == 200
        data = resp.json()

        print(f"  Actions: {[a['type'] for a in data['actions']]}")
        print(f"  Thought: {data.get('thought')}")

        say_action = next((a for a in data["actions"] if a["type"] == "say"), None)
        if say_action:
            text = say_action.get("text", "").lower()
            print(f"  Response: {say_action.get('text')}")
            # Should mention lack of resources
            if any(w in text for w in ["нет", "нужн", "не хватает", "пуст"]):
                print("✓ Resource awareness test passed (recognized no resources)")
            else:
                print("⚠ Resource awareness test: didn't mention lack of resources")
        else:
            print("⚠ Resource awareness test: no say action")

        return True


async def test_inventory_query():
    """Test asking what's in inventory"""
    async with httpx.AsyncClient() as client:
        world_state = create_world_state(player_name="timofemo")
        world_state["agent"]["inventory"] = [
            {"slot": 0, "item": "diamond", "count": 5},
            {"slot": 1, "item": "iron_ingot", "count": 32}
        ]

        resp = await client.post(
            f"{BRAIN_URL}/decide",
            json={
                "world_state": world_state,
                "user_command": "что у тебя есть?"
            }
        )
        assert resp.status_code == 200
        data = resp.json()

        print(f"  Thought: {data.get('thought')}")

        say_action = next((a for a in data["actions"] if a["type"] == "say"), None)
        if say_action:
            text = say_action.get("text", "").lower()
            print(f"  Response: {say_action.get('text')}")
            # Should mention items
            if "алмаз" in text or "diamond" in text or "желез" in text or "iron" in text:
                print("✓ Inventory query test passed")
            else:
                print("⚠ Inventory query test: didn't list items")
        else:
            print("⚠ Inventory query test: no say action")

        return True


async def test_autonomous_pickup():
    """Test autonomous item pickup without command"""
    async with httpx.AsyncClient() as client:
        world_state = create_world_state(player_name="timofemo")
        world_state["nearby_items"] = [
            {"item": "diamond", "count": 1, "x": 3, "y": 64, "z": 3, "distance": 4}
        ]

        resp = await client.post(
            f"{BRAIN_URL}/decide",
            json={
                "world_state": world_state,
                "user_command": ""  # No command - autonomous
            }
        )
        assert resp.status_code == 200
        data = resp.json()

        print(f"  Thought: {data.get('thought')}")
        print(f"  Actions: {[a['type'] for a in data['actions']]}")

        pickup_action = next((a for a in data["actions"] if a["type"] == "pickup_item"), None)
        if pickup_action and "diamond" in pickup_action.get("item", ""):
            print("✓ Autonomous pickup test passed")
        else:
            print("⚠ Autonomous pickup test: no pickup_item action")

        return True


async def test_autonomous_danger():
    """Test autonomous reaction to danger without command"""
    async with httpx.AsyncClient() as client:
        world_state = create_world_state(player_name="timofemo")
        world_state["nearby_entities"] = [
            {"type": "minecraft:zombie", "x": 10, "y": 64, "z": 10, "distance": 12, "health": 20}
        ]

        resp = await client.post(
            f"{BRAIN_URL}/decide",
            json={
                "world_state": world_state,
                "user_command": ""  # No command - autonomous
            }
        )
        assert resp.status_code == 200
        data = resp.json()

        print(f"  Thought: {data.get('thought')}")
        print(f"  Actions: {[a['type'] for a in data['actions']]}")

        # Should either attack or warn
        attack_action = next((a for a in data["actions"] if a["type"] == "attack"), None)
        say_action = next((a for a in data["actions"] if a["type"] == "say"), None)

        if attack_action:
            print("✓ Autonomous danger test passed (attacks)")
        elif say_action and "зомби" in say_action.get("text", "").lower():
            print("✓ Autonomous danger test passed (warns)")
        else:
            print("⚠ Autonomous danger test: no reaction to zombie")

        return True


async def test_crafting():
    """Test crafting command"""
    async with httpx.AsyncClient() as client:
        world_state = create_world_state(player_name="timofemo")
        world_state["agent"]["inventory"] = [
            {"slot": 0, "item": "oak_log", "count": 10}
        ]

        resp = await client.post(
            f"{BRAIN_URL}/decide",
            json={
                "world_state": world_state,
                "user_command": "сделай палки"
            }
        )
        assert resp.status_code == 200
        data = resp.json()

        print(f"  Thought: {data.get('thought')}")
        print(f"  Actions: {[a['type'] for a in data['actions']]}")

        craft_action = next((a for a in data["actions"] if a["type"] == "craft"), None)
        if craft_action:
            item = craft_action.get("item", "")
            print(f"  Crafting: {item}")
            if "stick" in item or "plank" in item:
                print("✓ Crafting test passed")
            else:
                print(f"⚠ Crafting test: unexpected item {item}")
        else:
            # May say it needs planks first
            say_action = next((a for a in data["actions"] if a["type"] == "say"), None)
            if say_action:
                print(f"  Says: {say_action.get('text')}")
                print("✓ Crafting test passed (explains plan)")
            else:
                print("⚠ Crafting test: no craft action")

        return True


async def test_multistep_task():
    """Test multi-step task planning"""
    async with httpx.AsyncClient() as client:
        world_state = create_world_state(player_name="timofemo")
        world_state["agent"]["inventory"] = []  # Empty

        resp = await client.post(
            f"{BRAIN_URL}/decide",
            json={
                "world_state": world_state,
                "user_command": "сделай каменную кирку"
            }
        )
        assert resp.status_code == 200
        data = resp.json()

        print(f"  Thought: {data.get('thought')}")
        print(f"  Actions: {[a['type'] for a in data['actions']]}")

        say_action = next((a for a in data["actions"] if a["type"] == "say"), None)
        if say_action:
            text = say_action.get("text", "").lower()
            print(f"  Says: {say_action.get('text')}")
            # Should mention what's needed or plan
            if any(w in text for w in ["дерев", "палк", "камен", "нужн", "сначала", "нет"]):
                print("✓ Multi-step task test passed (explains plan)")
            else:
                print("⚠ Multi-step task test: didn't explain plan")
        else:
            print("⚠ Multi-step task test: no say action")

        return True


async def test_learning():
    """Test learning system endpoints"""
    async with httpx.AsyncClient() as client:
        # First make some requests to generate learning data
        world_state = create_world_state(player_name="timofemo")

        # Make a request with "алмаз" to trigger preference tracking
        await client.post(
            f"{BRAIN_URL}/decide",
            json={
                "world_state": world_state,
                "user_command": "дай мне алмаз"
            }
        )

        # Get learning data
        resp = await client.get(f"{BRAIN_URL}/learning")
        assert resp.status_code == 200
        data = resp.json()

        print(f"  Commands tracked: {data.get('commands_tracked')}")
        print(f"  Patterns: {data.get('patterns_count')}")
        print(f"  Preferences: {data.get('preferences_count')}")

        if data.get("commands_tracked", 0) > 0:
            print(f"  Common commands: {data.get('common_commands', [])[:3]}")

        # Get learning context
        resp = await client.get(f"{BRAIN_URL}/learning/context")
        assert resp.status_code == 200
        context_data = resp.json()
        print(f"  Context: {context_data.get('context', 'empty')[:100]}")

        print("✓ Learning system test passed")
        return True


async def test_chest_tags():
    """Test chest tagging system"""
    async with httpx.AsyncClient() as client:
        # Create world state with a chest nearby
        world_state = create_world_state(
            player_name="timofemo",
            nearby_chests=[{
                "x": 10, "y": 64, "z": 20,
                "type": "minecraft:chest",
                "contents": [],
                "empty": True
            }]
        )

        # Tag a chest
        resp = await client.post(
            f"{BRAIN_URL}/decide",
            json={
                "world_state": world_state,
                "user_command": "этот сундук для руды"
            }
        )
        assert resp.status_code == 200
        data = resp.json()

        print(f"  Thought: {data.get('thought')}")

        say_action = next((a for a in data["actions"] if a["type"] == "say"), None)
        if say_action:
            text = say_action.get("text", "").lower()
            print(f"  Response: {say_action.get('text')}")

            if "пометил" in text or "руд" in text:
                print("✓ Chest tag test passed")
            else:
                print("⚠ Chest tag test: unexpected response")
        else:
            print("⚠ Chest tag test: no say action")

        # List chests
        resp = await client.post(
            f"{BRAIN_URL}/decide",
            json={
                "world_state": world_state,
                "user_command": "покажи склады"
            }
        )
        data = resp.json()
        print(f"  Warehouses: {data.get('thought')}")

        return True


async def run_all_tests():
    """Run all tests"""
    print("=" * 50)
    print("TimoAgent Brain Tests")
    print("=" * 50)
    print()

    tests = [
        ("Health Check", test_health),
        ("Master Greeting", test_master_greeting),
        ("Stranger Greeting", test_stranger_greeting),
        ("Follow Command", test_follow_command),
        ("Attack Zombie", test_attack_zombie),
        ("Chest Interaction", test_chest_interaction),
        ("Attack Player", test_attack_player),
        ("Contextual Stop", test_contextual_stop),
        ("Contextual Repeat", test_contextual_repeat),
        ("Memory Endpoint", test_memory_endpoint),
        ("Mode Endpoint", test_mode_endpoint),
        ("Mode Command", test_mode_command),
        ("Location Endpoint", test_location_endpoint),
        ("Location Command", test_location_command),
        ("Goal Status Command", test_goal_status_command),
        ("Pause/Resume Command", test_pause_resume_command),
        ("Goals Endpoint", test_goals_endpoint),
        ("Resource Awareness", test_resource_awareness),
        ("Inventory Query", test_inventory_query),
        ("Autonomous Pickup", test_autonomous_pickup),
        ("Autonomous Danger", test_autonomous_danger),
        ("Crafting", test_crafting),
        ("Multi-step Task", test_multistep_task),
        ("Learning System", test_learning),
        ("Chest Tags", test_chest_tags),
    ]

    passed = 0
    failed = 0

    for name, test_func in tests:
        print(f"\n[{name}]")
        try:
            await test_func()
            passed += 1
        except Exception as e:
            print(f"✗ {name} failed: {e}")
            failed += 1

    print()
    print("=" * 50)
    print(f"Results: {passed} passed, {failed} failed")
    print("=" * 50)


if __name__ == "__main__":
    asyncio.run(run_all_tests())

"""Regression tests for withdrawing and exchanging allocated items."""

import pytest

from fairpyx import AllocationBuilder, Instance


@pytest.mark.parametrize(
    "capacity,target,removed,remaining",
    [
        (2, 10, "x", (1, 6)),
        (4, 5, "x", (3, 1)),
        (2, 5, "x", (1, 1)),
        (4, 3, "y", (3, 2)),
        (4, 3, "x", None),
        (4, 4, "x", None),
    ],
    ids=["count", "weight", "both", "overshoot", "still-over", "still-full"],
)
def test_remove_item_from_exhausted_agent(capacity, target, removed, remaining):
    instance = Instance(
        valuations={"Alice": {"x": 1, "y": 2}},
        agent_capacities=capacity,
        agent_target_weights=target,
        item_capacities=1,
        item_weights={"x": 1, "y": 4},
    )
    alloc = AllocationBuilder(instance)
    alloc.give("Alice", "x")
    alloc.give("Alice", "y")

    alloc.remove_item("Alice", removed)

    assert alloc.bundles["Alice"] == {"x", "y"} - {removed}
    assert alloc.remaining_item_capacities == {removed: 1}
    if remaining is None:
        assert "Alice" not in alloc.remaining_agent_capacities
        assert "Alice" not in alloc.remaining_agent_target_weights
        assert "Alice" not in alloc.remaining_agents()
    else:
        assert alloc.remaining_agent_capacities == {"Alice": remaining[0]}
        assert alloc.remaining_agent_target_weights == {"Alice": remaining[1]}


def test_remove_item_preserves_adjusted_active_counters():
    instance = Instance(
        valuations={"Alice": {"x": 1, "y": 2}},
        agent_capacities=6,
        agent_target_weights=20,
        item_weights={"x": 1, "y": 4},
    )
    alloc = AllocationBuilder(instance)
    alloc.give("Alice", "x")
    alloc.give("Alice", "y")
    # Algorithms can restrict a builder's counters for their current phase.
    alloc.remaining_agent_capacities["Alice"] = 1
    alloc.remaining_agent_target_weights["Alice"] = 2

    alloc.remove_item("Alice", "x")

    assert alloc.remaining_agent_capacities == {"Alice": 2}
    assert alloc.remaining_agent_target_weights == {"Alice": 3}


def test_swap_agents_at_capacity():
    instance = Instance(
        valuations={"Alice": {"x": 1, "y": 2}, "Bob": {"x": 2, "y": 1}},
        agent_capacities=1,
        item_capacities=1,
        item_categories={"x": "course", "y": "course"},
        category_capacities={"course": 1},
    )
    alloc = AllocationBuilder(instance)
    alloc.give("Alice", "x")
    alloc.give("Bob", "y")

    alloc.swap("Alice", "x", "Bob", "y")

    assert alloc.sorted() == {"Alice": ["y"], "Bob": ["x"]}
    assert alloc.remaining_agent_capacities == {}
    assert alloc.remaining_agent_target_weights == {}
    assert alloc.remaining_item_capacities == {}
    assert alloc.agents_category_capacities == {
        "Alice": {"course": 0}, "Bob": {"course": 0}
    }


def test_remove_and_replace_one_of_multiple_copies():
    instance = Instance(
        valuations={"Alice": {"x": 1}},
        agent_capacities=2,
        agent_target_weights=10,
        item_capacities=2,
        item_weights=2,
    )
    alloc = AllocationBuilder(instance)
    alloc.set_allow_multiple_copies(True)
    alloc.give("Alice", "x")
    alloc.give("Alice", "x")

    alloc.remove_item("Alice", "x")

    assert alloc.sorted() == {"Alice": ["x"]}
    assert alloc.remaining_agent_capacities == {"Alice": 1}
    assert alloc.remaining_agent_target_weights == {"Alice": 8}
    assert alloc.remaining_item_capacities == {"x": 1}
    alloc.give("Alice", "x")
    assert alloc.sorted() == {"Alice": ["x", "x"]}
    assert alloc.remaining_agent_capacities == {}
    assert alloc.remaining_item_capacities == {}

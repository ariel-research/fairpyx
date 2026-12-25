"""
Test the utilitarian-matching algorithm.

Programmer: Erel Segal-Halevi
Since:  2023-07
"""

import pytest

import fairpyx
import numpy as np

NUM_OF_RANDOM_INSTANCES=10

def test_feasibility():
    for i in range(NUM_OF_RANDOM_INSTANCES):
        np.random.seed(i)
        instance = fairpyx.Instance.random_uniform(
            num_of_agents=70, num_of_items=10, normalized_sum_of_values=1000,
            agent_capacity_bounds=[2,6], 
            item_capacity_bounds=[20,40], 
            item_base_value_bounds=[1,1000],
            item_subjective_ratio_bounds=[0.5, 1.5]
            )
        allocation = fairpyx.divide(fairpyx.algorithms.utilitarian_matching, instance=instance)
        fairpyx.validate_allocation(instance, allocation, title=f"Seed {i}")

def test_agent_conflicts():
    # avi values x the most, but is not allowed to take it
    instance = fairpyx.Instance(
        valuations={"avi": {"x":5, "y":4, "z":3}, "beni": {"x":2, "y":3, "z":4}},
        agent_capacities=2, item_capacities=2,
        agent_conflicts={"avi": ["x"], "beni": []})
    allocation = fairpyx.divide(fairpyx.algorithms.utilitarian_matching, instance=instance)
    assert allocation == {"avi": ["y", "z"], "beni": ["y", "z"]}

    for i in range(NUM_OF_RANDOM_INSTANCES):
        np.random.seed(i)
        random_instance = fairpyx.Instance.random_uniform(
            num_of_agents=20, num_of_items=10, normalized_sum_of_values=1000,
            agent_capacity_bounds=[2,6],
            item_capacity_bounds=[5,10],
            item_base_value_bounds=[1,1000],
            item_subjective_ratio_bounds=[0.5, 1.5]
            )
        agent_conflicts = {
            agent: [item for item in random_instance.items if np.random.rand() < 0.3]
            for agent in random_instance.agents}
        instance = fairpyx.Instance(
            valuations={agent: {item: random_instance.agent_item_value(agent, item) for item in random_instance.items} for agent in random_instance.agents},
            agent_capacities={agent: random_instance.agent_capacity(agent) for agent in random_instance.agents},
            item_capacities={item: random_instance.item_capacity(item) for item in random_instance.items},
            agent_conflicts=agent_conflicts)
        allocation = fairpyx.divide(fairpyx.algorithms.utilitarian_matching, instance=instance)
        for agent, bundle in allocation.items():
            assert not set(bundle) & set(agent_conflicts[agent]), f"Seed {i}: {agent} got {bundle}, conflicts {agent_conflicts[agent]}"


if __name__ == "__main__":
     pytest.main(["-v",__file__])


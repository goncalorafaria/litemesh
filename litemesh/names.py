"""Deterministic public names for fixed teams."""

import random
import secrets


def public_agent_names(
    seed: int, maximum: int, pool_size: int | None
) -> dict[str, str]:
    """Assign one alias per agent without changing the policy's random stream."""
    labels = (
        random.Random(seed ^ 168928612).sample(range(1, pool_size + 1), maximum)
        if pool_size is not None
        else range(1, maximum + 1)
    )
    return {f"agent_{slot}": f"agent_{label}" for slot, label in enumerate(labels, 1)}


def team_names(row, config):
    """Use the same aliases and peer presentation for fixed search and terminal teams."""
    seed = (
        int(row["evaluation_seed"])
        if "evaluation_seed" in row
        else secrets.randbits(64) ^ config.seed
    )
    aliases = public_agent_names(seed, config.max_agents, config.agent_name_pool_size)
    partner_orders = {}
    for index, name in enumerate(aliases.values(), 1):
        peers = [peer for peer in aliases.values() if peer != name]
        if config.agent_name_pool_size is not None:
            random.Random(seed ^ index * 184843746).shuffle(peers)
        partner_orders[name] = peers
    return seed, aliases, partner_orders

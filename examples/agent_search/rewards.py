"""Shared answer correctness with per-agent termination and token costs."""


def reward_components(
    *,
    team_success,
    submitted,
    any_submitted,
    tokens,
    budget,
    token_cost=0.05,
    nontermination_cost=0.2,
    no_submission_cost=0.2,
):
    length_penalty = team_success * token_cost * min(1.0, max(0.0, tokens / budget))
    termination_penalty = nontermination_cost if not submitted else 0.0
    missing_penalty = no_submission_cost if not any_submitted else 0.0
    return {
        "unpenalized_success": float(team_success),
        "applied_token_penalty": length_penalty,
        "applied_nontermination_penalty": termination_penalty,
        "applied_no_submission_penalty": missing_penalty,
        "reward": team_success - length_penalty - termination_penalty - missing_penalty,
    }

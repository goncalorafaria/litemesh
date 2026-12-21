"""Read-only inspection of an assembled mesh. Never include prompts or payloads."""


def watch_label(rule):
    filters = []
    if rule.sender is not None:
        filters.append(f"from={rule.sender}")
    if rule.resource_id is not None:
        filters.append(f"id={rule.resource_id}")
    if rule.external:
        filters.append("external")
    return rule.event + (f"({', '.join(filters)})" if filters else "")


def subscriptions(tool):
    if tool is None:
        return "disabled"
    return ", ".join(sorted(watch_label(w) for w in tool.subscriptions)) or "none"


def budget_label(name, rule):
    details = [f"{rule.limit:,} {rule.resource} / {rule.scope}"]
    if rule.tools:
        details.append(", ".join(rule.tools))
    if rule.costs:
        details.append(", ".join(f"{k}={v}" for k, v in rule.costs.items()))
    if rule.warn_at:
        details.append(f"warn at {rule.warn_at:,}")
    return f"{name} · " + " · ".join(details)


def describe_mesh(mesh):
    plugins = ", ".join(type(plugin).__name__ for plugin in mesh.plugins)
    lines = [
        type(mesh).__name__,
        f"├── Termination · {type(mesh.termination).__name__}",
        f"├── Plugins · {plugins or 'none'}",
        f"├── Agents ({len(mesh.agents)})",
    ]
    for index, agent in enumerate(mesh.agents.values(), 1):
        last = index == len(mesh.agents)
        branch = "└──" if last else "├──"
        indent = "│       " if last else "│   │   "
        parent = f" · parent={agent.parent_id}" if agent.parent_id else ""
        lines.append(f"│   {branch} {agent.id} · {agent.status}{parent}")
        tools = [schema["function"]["name"] for schema in mesh.schemas(agent.id)]
        lines.append(f"{indent}├── Tools · {', '.join(tools) or 'none'}")
        waits = subscriptions(agent.port.wait)
        notices = subscriptions(agent.port.notifications)
        if waits == notices:
            lines.append(f"{indent}└── Watches · {waits}")
        else:
            lines.append(f"{indent}├── Wait · {waits}")
            lines.append(f"{indent}└── Notifications · {notices}")
    rules = mesh.budgets.rules
    lines.append("└── Budgets" if rules else "└── Budgets · none")
    for index, (name, rule) in enumerate(rules.items(), 1):
        branch = "└──" if index == len(rules) else "├──"
        lines.append(f"    {branch} {budget_label(name, rule)}")
    return "\n".join(lines)

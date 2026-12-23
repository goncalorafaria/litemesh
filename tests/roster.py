"""Test fixtures for exercising tools without making model calls."""

from litemesh import Agent, Mesh, Messaging, Role, Submissions


async def add_peer(mesh, name, watchers=None, *, tools=None):
    if tools is None:
        tools = mesh.tools
        if watchers is None:
            watchers = [
                watch
                for plugin in tools
                if isinstance(plugin, (Messaging, Submissions))
                for watch in plugin.watchers()
            ]
    role = Role(starting_messages=[], tools=tools, watchers=watchers)
    return await mesh.add_agent(role.create(name))


async def fixed_mesh(ports, *plugins, **kwargs):
    mesh = Mesh(*plugins, **kwargs)
    try:
        for index, port in enumerate(ports, 1):
            agent = Agent(
                port.name or f"agent_{index}", starting_messages=[], port=port
            )
            await mesh.add_agent(agent)
    except BaseException:
        await mesh.close()
        raise
    return mesh

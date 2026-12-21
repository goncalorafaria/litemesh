"""One model client shared by sequential conversations, without sharing their histories."""

from litemesh.inference import get_inference_engine_interface


class ChatCompletionModel:
    def __init__(self, client, config, *, group_id=None):
        self.client = client
        self.config = config
        self.backend = get_inference_engine_interface(config, group_id=group_id)
        self.group_id = self.backend.group_id

    async def complete(self, messages, tools, remaining, *, generated=None):
        if generated is None:
            generated = self.config.max_output_tokens_per_agent - remaining
        response = await self.client.chat.completions.create(
            model=self.config.model,
            messages=messages,
            tools=tools,
            temperature=self.config.temperature,
            max_tokens=remaining,
            parallel_tool_calls=False,
            extra_body=self.backend.request_body(generated),
        )
        if response.usage is None:
            raise RuntimeError(
                "Model server must return usage to enforce the output budget"
            )
        wire = response.choices[0].message.model_dump(exclude_none=True)
        # Preserve provider reasoning fields as well as ordinary content/tool calls.
        return {"message": wire, "output_tokens": response.usage.completion_tokens}

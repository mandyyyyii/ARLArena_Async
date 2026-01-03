# Tool Usage Flow in VERL Codebase

This document traces how tools are used in the codebase, from prompt formatting to tool execution and result handling.

## Overview

The tool usage flow follows this pattern:
1. **Prompt Formatting**: Tool schemas are added to the prompt via `apply_chat_template`
2. **Model Generation**: Model generates response, potentially including tool calls
3. **Tool Call Extraction**: Tool calls are extracted from model output using `ToolParser`
4. **Tool Execution**: Tools are executed asynchronously
5. **Result Appending**: Tool results are appended to messages and serve as next-round memory

---

## 1. Prompt Formatting with Tool Schemas

**Location**: `verl/experimental/agent_loop/tool_agent_loop.py`

### Where tool schemas are added to prompts:

**File**: `tool_agent_loop.py`, lines 201-227 (`_handle_pending_state`)

```python
async def _handle_pending_state(self, agent_data: AgentData, sampling_params: dict[str, Any]) -> AgentState:
    """Handle the pending state: prepare the prompt and start generation."""
    if self.processor is not None:
        raw_prompt = await self.loop.run_in_executor(
            None,
            lambda: self.processor.apply_chat_template(
                agent_data.messages,
                tools=self.tool_schemas,  # <-- Tool schemas added here
                add_generation_prompt=True,
                tokenize=False,
                **self.apply_chat_template_kwargs,
            ),
        )
    else:
        agent_data.prompt_ids = await self.loop.run_in_executor(
            None,
            lambda: self.tokenizer.apply_chat_template(
                agent_data.messages,
                tools=self.tool_schemas,  # <-- Tool schemas added here
                add_generation_prompt=True,
                tokenize=True,
                **self.apply_chat_template_kwargs,
            ),
        )
```

### How tool schemas are initialized:

**File**: `tool_agent_loop.py`, lines 112-115

```python
tool_config_path = config.actor_rollout_ref.rollout.multi_turn.tool_config_path
tool_list = initialize_tools_from_config(tool_config_path) if tool_config_path else []
self.tools = {tool.name: tool for tool in tool_list}
self.tool_schemas = [tool.tool_schema.model_dump(exclude_unset=True, exclude_none=True) for tool in tool_list]
```

**Tool Config**: `recipe/retool/sandbox_fusion_tool_config.yaml`
- Defines the tool class (`CustomSandboxFusionTool`)
- Specifies tool schema (name: `code_interpreter`, description, parameters)

**Key Point**: The `apply_chat_template` method (from HuggingFace transformers) formats the messages with tool schemas according to the model's chat template. This tells the model what tools are available and how to call them.

---

## 2. Model Output Generation

**Location**: `verl/experimental/agent_loop/tool_agent_loop.py`

**File**: `tool_agent_loop.py`, lines 229-278 (`_handle_generating_state`)

The model generates a response that may contain tool calls:

```python
async def _handle_generating_state(
    self, agent_data: AgentData, sampling_params: dict[str, Any], ignore_termination: bool = False
) -> AgentState:
    """Handle the generating state: generate model response and check for tool calls."""
    with simple_timer("generate_sequences", agent_data.metrics):
        output = await self.server_manager.generate(
            request_id=agent_data.request_id,
            prompt_ids=agent_data.prompt_ids,
            sampling_params=sampling_params,
            image_data=agent_data.image_data,
        )
    
    agent_data.response_ids = output.token_ids
    # ... store response ...
    
    # Extract tool calls
    _, agent_data.tool_calls = await self.tool_parser.extract_tool_calls(agent_data.response_ids)
```

---

## 3. Tool Call Extraction

**Location**: `verl/experimental/agent_loop/tool_parser.py`

### Extraction happens here:

**File**: `tool_agent_loop.py`, line 262
```python
_, agent_data.tool_calls = await self.tool_parser.extract_tool_calls(agent_data.response_ids)
```

### Tool Parser Implementation:

**File**: `tool_parser.py`

The codebase uses different parsers based on the model format. For "hermes" format (used in your config):

**File**: `tool_parser.py`, lines 75-106 (`HermesToolParser`)

```python
@ToolParser.register("hermes")
class HermesToolParser(ToolParser):
    def __init__(self, tokenizer) -> None:
        super().__init__(tokenizer)
        self.tool_call_start_token: str = "<tool_call>"
        self.tool_call_end_token: str = "</tool_call>"
        self.tool_call_regex = regex.compile(r"<tool_call>(.*?)</tool_call>", regex.DOTALL)

    async def extract_tool_calls(self, responses_ids: list[int]) -> tuple[str, list[FunctionCall]]:
        loop = asyncio.get_running_loop()
        text = await loop.run_in_executor(None, self.tokenizer.decode, responses_ids)
        
        if self.tool_call_start_token not in text or self.tool_call_end_token not in text:
            return text, []
        
        matches = self.tool_call_regex.findall(text)
        function_calls = []
        for match in matches:
            try:
                function_call = json.loads(match)
                name, arguments = function_call["name"], function_call["arguments"]
                function_calls.append(FunctionCall(name=name, arguments=json.dumps(arguments, ensure_ascii=False)))
            except Exception as e:
                logger.error(f"Failed to decode tool call: {e}")
        
        # remaining text exclude tool call tokens
        content = self.tool_call_regex.sub("", text)
        return content, function_calls
```

**Extraction Process**:
1. Decode token IDs to text
2. Search for `<tool_call>...</tool_call>` patterns using regex
3. Parse JSON inside tool call tags
4. Extract function name and arguments
5. Return remaining content (without tool call tags) and list of `FunctionCall` objects

**For CustomSandboxFusionTool**: The tool also extracts code from markdown code blocks:

**File**: `recipe/retool/retool.py`, lines 38-45

```python
def __init__(self, config: dict, tool_schema: OpenAIFunctionToolSchema):
    super().__init__(config, tool_schema)
    self.code_pattern = re.compile(r"```python(.*?)```", re.DOTALL)

async def execute(self, instance_id: str, parameters: dict[str, Any], **kwargs):
    code = parameters["code"]
    matches = self.code_pattern.findall(code)
    if matches:
        code = matches[0].strip()  # Extract code from markdown blocks
```

---

## 4. Tool Execution

**Location**: `verl/experimental/agent_loop/tool_agent_loop.py`

**File**: `tool_agent_loop.py`, lines 280-397 (`_handle_processing_tools_state`)

### Execution Flow:

```python
async def _handle_processing_tools_state(self, agent_data: AgentData) -> AgentState:
    """Handle the processing tools state: execute tool calls and prepare tool responses."""
    add_messages: list[dict[str, Any]] = []
    
    # Prepare parallel tool calls
    tasks = []
    tool_call_names = []
    for tool_call in agent_data.tool_calls[: self.max_parallel_calls]:
        tasks.append(self._call_tool(tool_call, agent_data.tools_kwargs, agent_data))
        tool_call_names.append(tool_call.name)
    
    # Execute tools in parallel
    with simple_timer("tool_calls", agent_data.metrics):
        responses = await asyncio.gather(*tasks)
    
    # Process tool responses
    for tool_response, tool_reward, _ in responses:
        # Create message from tool response
        message = {"role": "tool", "content": tool_response.text or ""}
        add_messages.append(message)
        # ... handle images/videos if present ...
    
    agent_data.messages.extend(add_messages)  # <-- Append tool results to messages
```

### Individual Tool Call:

**File**: `tool_agent_loop.py`, lines 450-498 (`_call_tool`)

```python
async def _call_tool(
    self, tool_call: FunctionCall, tools_kwargs: dict[str, Any], agent_data: AgentData
) -> tuple[ToolResponse, float, dict]:
    """Call tool and return tool response."""
    tool, instance_id = None, None
    try:
        tool_name = tool_call.name
        tool_args = json.loads(tool_call.arguments)
        tool = self.tools[tool_name]
        kwargs = tools_kwargs.get(tool_name, {})
        instance_id, _ = await tool.create(create_kwargs=kwargs.get("create_kwargs", {}))
        tool_execution_response, tool_reward, res = await tool.execute(
            instance_id, tool_args, agent_data=agent_data
        )
    finally:
        if tool and instance_id:
            await tool.release(instance_id)
    
    return ToolResponse(**tool_response_kwargs), tool_reward, res
```

### CustomSandboxFusionTool Execution:

**File**: `recipe/retool/retool.py`, lines 40-64

```python
async def execute(self, instance_id: str, parameters: dict[str, Any], **kwargs):
    code = parameters["code"]
    matches = self.code_pattern.findall(code)
    if matches:
        code = matches[0].strip()
    
    # Add print statement if needed
    lines = code.split("\n")
    for i, line in reversed(list(enumerate(lines))):
        if line == "":
            continue
        if not lines[i].startswith("print"):
            lines[i] = f"print({line})"
        break
    code = "\n".join(lines)
    
    # Execute code via sandbox
    result = await self.execution_pool.execute.remote(
        self.execute_code, instance_id, code, timeout, language
    )
    return result, None, None
```

---

## 5. Appending Tool Results to Messages (Next-Round Memory)

**Location**: `verl/experimental/agent_loop/tool_agent_loop.py`

**File**: `tool_agent_loop.py`, lines 344-397

### Step 1: Append assistant message (if needed) and tool response messages

**Note**: The assistant message containing tool calls may be added to messages in some cases (e.g., when interaction is enabled), but the key point is that tool responses are always added.

```python
# After tool execution (line 344)
agent_data.messages.extend(add_messages)  # Tool responses added as {"role": "tool", "content": "..."}
```

The `add_messages` list contains tool response messages formatted as:
- `{"role": "tool", "content": tool_response.text}` for text-only responses
- `{"role": "tool", "content": [{"type": "image"}, {"type": "text", "text": "..."}]}` for multimodal responses

### Step 2: Format tool responses for next generation

```python
# Update prompt with tool responses (lines 346-379)
if self.processor is not None:
    raw_tool_response = await self.loop.run_in_executor(
        None,
        lambda: self.processor.apply_chat_template(
            add_messages,  # Tool response messages
            add_generation_prompt=True,
            tokenize=False,
            **self.apply_chat_template_kwargs,
        ),
    )
    model_inputs = self.processor(text=[raw_tool_response], images=current_images, return_tensors="pt")
    response_ids = model_inputs.pop("input_ids").squeeze(0).tolist()
else:
    response_ids = await self.loop.run_in_executor(
        None,
        lambda: self.tokenizer.apply_chat_template(add_messages, add_generation_prompt=True, tokenize=True),
    )
```

### Step 3: Update prompt_ids and response_mask

```python
# Update prompt_ids and response_mask (lines 392-396)
agent_data.prompt_ids += response_ids  # Append tool response tokens
agent_data.response_mask += [0] * len(response_ids)  # Mark as prompt (not response)
if agent_data.response_logprobs:
    agent_data.response_logprobs += [0.0] * len(response_ids)

agent_data.user_turns += 1
return AgentState.GENERATING  # Return to generation state
```

**Key Points**:
- Tool results are appended to `agent_data.messages` with `{"role": "tool", "content": "..."}`
- These messages are then formatted using `apply_chat_template` and tokenized
- The tokenized tool responses are appended to `agent_data.prompt_ids`
- `response_mask` marks these tokens as `0` (prompt) rather than `1` (response)
- The state machine returns to `GENERATING`, so the next generation will see the tool results in the prompt

---

## Complete Flow Diagram

```
1. PENDING State
   └─> Format prompt with tool schemas via apply_chat_template(tools=self.tool_schemas)
   └─> Tokenize prompt → agent_data.prompt_ids
   └─> Transition to GENERATING

2. GENERATING State
   └─> Call server_manager.generate() → model generates response
   └─> Store response_ids
   └─> Extract tool calls: tool_parser.extract_tool_calls(response_ids)
   └─> If tool_calls found → Transition to PROCESSING_TOOLS
   └─> Else → Transition to TERMINATED

3. PROCESSING_TOOLS State
   └─> For each tool_call:
       └─> Call tool.execute() → get tool_response
       └─> Create message: {"role": "tool", "content": tool_response.text}
   └─> Append messages to agent_data.messages
   └─> Format tool messages via apply_chat_template()
   └─> Tokenize tool responses → append to agent_data.prompt_ids
   └─> Update response_mask (mark as prompt tokens)
   └─> Transition back to GENERATING (with tool results in prompt)

4. GENERATING State (again, with tool results)
   └─> Model sees tool results in prompt_ids
   └─> Model generates next response (possibly using tool results)
   └─> Loop continues...
```

---

## Key Files Summary

1. **Prompt Formatting**: `verl/experimental/agent_loop/tool_agent_loop.py` (lines 201-227)
2. **Tool Call Extraction**: `verl/experimental/agent_loop/tool_parser.py` (HermesToolParser)
3. **Tool Execution**: `verl/experimental/agent_loop/tool_agent_loop.py` (lines 280-397, 450-498)
4. **Tool Implementation**: `recipe/retool/retool.py` (CustomSandboxFusionTool)
5. **Result Appending**: `verl/experimental/agent_loop/tool_agent_loop.py` (lines 344-397)
6. **Config**: `recipe/retool/sandbox_fusion_tool_config.yaml`

---

## Configuration

From your shell script (`dapo_7b_async_retool.sh`):
- `tool_config_path=recipe/retool/sandbox_fusion_tool_config.yaml` (line 36)
- `actor_rollout_ref.rollout.multi_turn.tool_config_path=$tool_config_path` (line 163)
- `actor_rollout_ref.rollout.multi_turn.format=hermes` (line 164) - determines which parser to use


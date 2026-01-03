# Tool Usage Comparison: agent_utils.py vs VERL Tool Agent Loop

This document compares two different approaches to tool usage in the codebase:
1. **agent_utils.py approach**: Uses regex to extract code from markdown blocks (no `<tool_call>` tags)
2. **VERL tool_agent_loop approach**: Uses structured `<tool_call>` tags with ToolParser

---

## Key Differences

### 1. Code Extraction Method

#### agent_utils.py (Regex-based)
**Location**: `ARLArena/recipe/math_agent/agent_utils.py`, lines 600-614

```python
pattern = r"```(?:py|python)?\n(.*?)\n```"
for i, prediction in enumerate(predictions):
    match = re.search(pattern, prediction, re.DOTALL)
    if match:
        code = match.group(1).strip()
        use_code[i] = 1
    else:
        code = None
        use_code[i] = 0
```

**Characteristics**:
- Extracts code from markdown code blocks: ` ```python ... ``` `
- No structured tool call format required
- Model just writes code in markdown format
- Simpler, more flexible approach

#### VERL tool_agent_loop (Structured tags)
**Location**: `verl/experimental/agent_loop/tool_parser.py`, lines 75-106

```python
# HermesToolParser
self.tool_call_start_token: str = "<tool_call>"
self.tool_call_end_token: str = "</tool_call>"
self.tool_call_regex = regex.compile(r"<tool_call>(.*?)</tool_call>", regex.DOTALL)

# Extract tool calls
matches = self.tool_call_regex.findall(text)
for match in matches:
    function_call = json.loads(match)
    name, arguments = function_call["name"], function_call["arguments"]
    function_calls.append(FunctionCall(name=name, arguments=json.dumps(arguments)))
```

**Characteristics**:
- Requires structured `<tool_call>` tags with JSON inside
- Model must output: `<tool_call>{"name": "code_interpreter", "arguments": {"code": "..."}}</tool_call>`
- More structured, follows OpenAI function calling format
- Tool schemas are provided in the prompt via `apply_chat_template(tools=self.tool_schemas)`

---

## 2. Tool Execution

### agent_utils.py
**Location**: `agent_utils.py`, lines 648-686

```python
if tasks:
    sandbox_success, sandbox_stdout, sandbox_stderr = asyncio.run(
        parallel_sandbox(tasks, num_processes=256)
    )
    for j, env_idx in enumerate(index_mapping):
        success = sandbox_success[j]
        stdout = str(sandbox_stdout[j])
        stderr = str(sandbox_stderr[j])
        
        obs = ""
        if len(stderr) > 0:
            truncated_stderr = truncate_content(
                "\n".join(stderr_lines[-self.error_n_line :]), max_length=512
            )
            obs = f"\nCode execution result: {truncated_stderr}\n"
        elif len(stdout) > 0:
            truncated_stdout = truncate_content(stdout, max_length=512)
            obs = f"\nCode execution result: {truncated_stdout}\n"
        else:
            if not success:
                obs = "\nCode execution result: interpreter timeout\n"
            else:
                obs = "\nCode execution result: \n"
        next_obs[env_idx] = obs
```

**Result Format**: Plain text string
- `"\nCode execution result: {stdout}\n"` for success
- `"\nCode execution result: {stderr}\n"` for errors
- `"\nCode execution result: interpreter timeout\n"` for timeouts

### VERL tool_agent_loop
**Location**: `verl/experimental/agent_loop/tool_agent_loop.py`, lines 450-498

```python
async def _call_tool(self, tool_call: FunctionCall, tools_kwargs: dict[str, Any], agent_data: AgentData):
    tool_name = tool_call.name
    tool_args = json.loads(tool_call.arguments)
    tool = self.tools[tool_name]
    instance_id, _ = await tool.create(...)
    tool_execution_response, tool_reward, res = await tool.execute(
        instance_id, tool_args, agent_data=agent_data
    )
    return ToolResponse(**tool_response_kwargs), tool_reward, res
```

**Result Format**: Structured `ToolResponse` object
- `ToolResponse(text="...")` for text results
- `ToolResponse(image=..., text="...")` for multimodal results
- Can include rewards and metrics

---

## 3. Appending Tool Results to Next Turn Input

### agent_utils.py Approach
**Location**: `agent_utils.py`, lines 205-234, 504-505

```python
# After tool execution, get next_obs (tool results as strings)
next_obs_ids = self._process_next_obs(next_obs)  # Tokenize tool result strings

# Update rolling state by concatenating:
# [previous_prompt + previous_response + tool_result]
rollings = self._update_rolling_state(rollings, responses_ids, next_obs_ids)

def _update_rolling_state(self, rollings, cur_responses, next_obs_ids):
    # Concatenate: previous input + current response + tool result
    new_input_ids = self.tensor_fn.concatenate_with_padding(
        [rollings.batch["input_ids"], cur_responses, next_obs_ids]
    )
    # ... create attention mask, position ids ...
    return new_rollings
```

**Next Turn Input Structure**:
```
[Initial Prompt] + [Turn 1 Response] + [Tool Result 1] + [Turn 2 Response] + [Tool Result 2] + ...
```

**Example**:
```
Initial: "Solve: 2+2"
Turn 1: "Let me calculate:\n```python\nprint(2+2)\n```"
Tool Result 1: "\nCode execution result: 4\n"
Turn 2: "The answer is 4"
```

### VERL tool_agent_loop Approach
**Location**: `verl/experimental/agent_loop/tool_agent_loop.py`, lines 344-397

```python
# After tool execution, create tool response messages
add_messages = []
for tool_response, tool_reward, _ in responses:
    message = {"role": "tool", "content": tool_response.text or ""}
    add_messages.append(message)

# Append to messages
agent_data.messages.extend(add_messages)

# Format tool messages using chat template
if self.processor is not None:
    raw_tool_response = await self.loop.run_in_executor(
        None,
        lambda: self.processor.apply_chat_template(
            add_messages,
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
    response_ids = response_ids[len(self.system_prompt) :]

# Append tool response tokens to prompt_ids
agent_data.prompt_ids += response_ids
agent_data.response_mask += [0] * len(response_ids)  # Mark as prompt (not response)
```

**Next Turn Input Structure**:
```
[System Prompt] + [User Message] + [Assistant Message with tool_calls] + [Tool Response] + [Assistant Message] + ...
```

**Example** (for Hermes format):
```
System: "You are a helpful assistant..."
User: "Solve: 2+2"
Assistant: "Let me calculate: <tool_call>{"name": "code_interpreter", "arguments": {"code": "print(2+2)"}}</tool_call>"
Tool: "4"
Assistant: "The answer is 4"
```

---

## 4. How async_training Uses Tools

### Partial Rollout Support
**Location**: `recipe/fully_async_policy/agent_loop/partial_tool_agent_loop.py`, lines 161-191

```python
async def _handle_generating_state_partial(self, agent_data, sampling_params, ignore_termination=False):
    if self.enable_partial_rollout:
        response_ids, log_probs, is_cancel = await self.server_manager.generate_for_partial(
            request_id=agent_data.request_id,
            prompt_ids=agent_data.prompt_ids,
            sampling_params=sampling_params,
            image_data=agent_data.image_data,
        )
        
        if is_cancel:
            # Save the generated parts
            agent_data.response_ids = response_ids
            agent_data.prompt_ids += agent_data.response_ids
            agent_data.response_mask += [1] * len(response_ids)
            # ... return to allow resumption later
            return AgentState.GENERATING
```

**Key Feature**: Supports interruption and resumption
- When `partial_rollout=True`, generation can be cancelled mid-way
- Partial responses are saved in `agent_data`
- Can resume from where it left off after parameter sync

### Tool Result Appending in async_training

The flow is the same as regular tool_agent_loop, but with support for:
1. **Partial generation**: Can interrupt generation, sync parameters, then resume
2. **State preservation**: `agent_data` stores all state including tool calls and results
3. **Resumption**: After parameter sync, can continue from `PROCESSING_TOOLS` or `GENERATING` state

**Location**: `partial_tool_agent_loop.py`, lines 123-129

```python
def _restore_from_output(self, output: AgentLoopOutput) -> tuple[AgentData, AgentState]:
    """restore AgentState and AgentData from output"""
    agent_data = output.extra_fields.get("agent_data", None)
    agent_state = output.extra_fields.get("agent_state", None)
    return agent_data, agent_state
```

---

## 5. Next Turn Input Examples

### agent_utils.py Style

**Turn 1 Input**:
```
Solve the following problem step by step. You now have the ability to selectively write executable Python code...

User Question: What is 2+2?
```

**Turn 1 Output**:
```
Let me calculate:
```python
print(2+2)
```
```

**Tool Execution**:
- Extracts code: `print(2+2)`
- Executes: stdout = "4"
- Formats result: `"\nCode execution result: 4\n"`

**Turn 2 Input** (concatenated):
```
Solve the following problem step by step...

User Question: What is 2+2?

Let me calculate:
```python
print(2+2)
```

Code execution result: 4
```

**Turn 2 Output**:
```
The answer is 4.
```

### VERL tool_agent_loop Style (Hermes format)

**Turn 1 Input** (formatted by chat template):
```
<|im_start|>system
You are a helpful assistant. You have access to tools.
<|im_end|>
<|im_start|>user
What is 2+2?
<|im_end|>
<|im_start|>assistant
```

**Turn 1 Output**:
```
Let me calculate: <tool_call>{"name": "code_interpreter", "arguments": {"code": "print(2+2)"}}</tool_call>
```

**Tool Execution**:
- Extracts: `{"name": "code_interpreter", "arguments": {"code": "print(2+2)"}}`
- Executes code: stdout = "4"
- Creates message: `{"role": "tool", "content": "4"}`

**Turn 2 Input** (formatted by chat template):
```
<|im_start|>system
You are a helpful assistant. You have access to tools.
<|im_end|>
<|im_start|>user
What is 2+2?
<|im_end|>
<|im_start|>assistant
Let me calculate: <tool_call>{"name": "code_interpreter", "arguments": {"code": "print(2+2)"}}</tool_call>
<|im_end|>
<|im_start|>tool
4
<|im_end|>
<|im_start|>assistant
```

**Turn 2 Output**:
```
The answer is 4.
```

---

## 6. Key Differences Summary

| Aspect | agent_utils.py | VERL tool_agent_loop |
|--------|----------------|---------------------|
| **Code Extraction** | Regex: ` ```python ... ``` ` | Structured: `<tool_call>{"name": "...", "arguments": {...}}</tool_call>` |
| **Tool Schema** | Not used (implicit) | Provided via `apply_chat_template(tools=...)` |
| **Result Format** | Plain text: `"\nCode execution result: ...\n"` | Structured: `{"role": "tool", "content": "..."}` |
| **Next Turn Input** | Direct concatenation: `prompt + response + tool_result` | Chat template formatting: `apply_chat_template(messages)` |
| **State Management** | Manual tensor concatenation | Message-based with `agent_data.messages` |
| **Partial Rollout** | Not supported | Supported via `partial_tool_agent_loop` |
| **Flexibility** | More flexible (any code format) | More structured (requires specific format) |

---

## 7. Configuration

### agent_utils.py
- No special configuration needed
- Model just needs to output code in markdown blocks
- Prompt instructs model to use code blocks (see `fully_async_ppo_trainer_math.yaml` line 55)

### VERL tool_agent_loop
**Configuration**:
- `tool_config_path`: Path to tool config YAML (e.g., `recipe/retool/sandbox_fusion_tool_config.yaml`)
- `format`: Tool parser format (e.g., `hermes` or `gpt-oss`)
- `max_parallel_calls`: Maximum parallel tool calls
- `max_tool_response_length`: Maximum tool response length

**From shell script**:
```bash
actor_rollout_ref.rollout.multi_turn.tool_config_path=$tool_config_path
actor_rollout_ref.rollout.multi_turn.format=hermes
```

---

## 8. Detailed Next Turn Input Structure

### agent_utils.py: Token-level Concatenation

**Memory Structure**:
- `rollings.batch["input_ids"]`: Contains the full conversation history as token IDs
- Updated by concatenating: `[previous_ids, current_response_ids, tool_result_ids]`

**Example Token Sequence**:
```
[Initial Prompt Tokens] + [Response 1 Tokens] + [Tool Result 1 Tokens] + [Response 2 Tokens] + ...
```

**Text Representation**:
```
Initial: "Solve: 2+2"
  ↓ (tokenized)
[101, 234, 567, ...]  # Initial prompt tokens

Response 1: "Let me calculate:\n```python\nprint(2+2)\n```"
  ↓ (tokenized)
[234, 567, 890, ...]  # Response tokens

Tool Result 1: "\nCode execution result: 4\n"
  ↓ (tokenized)
[123, 456, 789, ...]  # Tool result tokens

Final input_ids = [101, 234, 567, ..., 234, 567, 890, ..., 123, 456, 789, ...]
```

### VERL tool_agent_loop: Message-based with Chat Template

**Memory Structure**:
- `agent_data.messages`: List of message dictionaries
- `agent_data.prompt_ids`: Token IDs of the full conversation
- Updated by appending tool messages, then re-formatting via chat template

**Message Structure**:
```python
agent_data.messages = [
    {"role": "user", "content": "Solve: 2+2"},
    {"role": "assistant", "content": "Let me calculate: <tool_call>...</tool_call>"},
    {"role": "tool", "content": "4"},  # ← Tool result appended here
    {"role": "assistant", "content": "The answer is 4"},
]
```

**Token Sequence** (after `apply_chat_template`):
```
[System Tokens] + [User Message Tokens] + [Assistant Message 1 Tokens] + 
[Tool Message Tokens] + [Assistant Message 2 Tokens] + ...
```

**Text Representation** (Hermes format):
```
<|im_start|>system
You are a helpful assistant...
<|im_end|>
<|im_start|>user
Solve: 2+2
<|im_end|>
<|im_start|>assistant
Let me calculate: <tool_call>{"name": "code_interpreter", "arguments": {"code": "print(2+2)"}}</tool_call>
<|im_end|>
<|im_start|>tool
4
<|im_end|>
<|im_start|>assistant
```

**Key Difference**: 
- `agent_utils.py`: Direct token concatenation, tool results are plain text tokens
- `VERL tool_agent_loop`: Message-based, tool results are formatted according to chat template (with role tags)

---

## 9. async_training Tool Handling with Partial Rollout

### Partial Rollout Flow

When `async_training.partial_rollout=True`, the system can interrupt generation mid-way to sync parameters, then resume.

**Location**: `recipe/fully_async_policy/agent_loop/partial_tool_agent_loop.py`

**State Machine with Partial Rollout**:

1. **GENERATING State** (can be interrupted):
   ```python
   if self.enable_partial_rollout:
       response_ids, log_probs, is_cancel = await self.server_manager.generate_for_partial(...)
       
       if is_cancel:
           # Save partial response
           agent_data.response_ids = response_ids
           agent_data.prompt_ids += agent_data.response_ids
           agent_data.response_mask += [1] * len(response_ids)
           return AgentState.GENERATING  # Return to allow resumption
   ```

2. **After Parameter Sync** (resume):
   ```python
   # Restore from cancelled output
   agent_data, state = self._restore_from_output(output)
   # Continue from where we left off
   state = await self._run_state_machine(agent_data, state, sampling_params, cancellation_event)
   ```

3. **PROCESSING_TOOLS State** (tool execution):
   - Same as regular tool_agent_loop
   - Tool results are appended to `agent_data.messages`
   - Tool response tokens are added to `agent_data.prompt_ids`

4. **Next GENERATING State** (with tool results):
   - `agent_data.prompt_ids` now contains: `[original_prompt + response + tool_result]`
   - Model generates next response using tool results

### Tool Result Appending in async_training

**Key Point**: Tool results are appended the same way as regular tool_agent_loop, but the state can be preserved and resumed.

**Flow**:
```
Turn 1: GENERATING → (interrupt) → Save state → Sync params → Resume
  ↓
Turn 1: GENERATING (continued) → Extract tool calls → PROCESSING_TOOLS
  ↓
Tool Execution → Append tool results to agent_data.messages
  ↓
Format tool messages → Append to agent_data.prompt_ids
  ↓
Turn 2: GENERATING (with tool results in prompt_ids)
```

**Example State Preservation**:
```python
# When cancelled, save state
output.extra_fields = {
    "is_cancel": True,
    "agent_data": agent_data,  # Contains messages, prompt_ids, tool_calls, etc.
    "agent_state": AgentState.GENERATING,  # Current state
}

# When resumed, restore state
agent_data = output.extra_fields["agent_data"]
state = output.extra_fields["agent_state"]
# agent_data.messages already contains tool results from previous turns
# agent_data.prompt_ids already contains tool result tokens
```

### Next Turn Input in async_training

After tool execution, the next turn input (`agent_data.prompt_ids`) contains:

```
[Initial Prompt Tokens] + 
[Turn 1 Response Tokens] + 
[Tool Result 1 Tokens] +  ← Appended via apply_chat_template
[Turn 2 Response Tokens] + 
[Tool Result 2 Tokens] + 
...
```

**Important**: Tool result tokens are marked as prompt tokens (`response_mask = 0`), not response tokens (`response_mask = 1`). This means:
- They're part of the input for next generation
- They're not included in the response for reward calculation
- They're included in the prompt for log probability calculation

**Code Reference**:
```python
# tool_agent_loop.py, lines 392-396
agent_data.prompt_ids += response_ids  # Tool result tokens
agent_data.response_mask += [0] * len(response_ids)  # Mark as prompt (0), not response (1)
```

---

## 10. When to Use Which Approach

### Use agent_utils.py approach when:
- You want maximum flexibility in code format
- Model doesn't support structured tool calling
- You prefer simple regex-based extraction
- You're doing custom environment loops

### Use VERL tool_agent_loop approach when:
- Model supports structured tool calling (e.g., Qwen, GPT-4)
- You want standardized tool interfaces
- You need partial rollout support
- You want to leverage chat template formatting
- You're using the standard VERL framework

---

## References

1. **agent_utils.py**: `/home/xw27/agent/ARLArena/recipe/math_agent/agent_utils.py`
2. **tool_agent_loop.py**: `/home/xw27/agent/verl/verl/experimental/agent_loop/tool_agent_loop.py`
3. **partial_tool_agent_loop.py**: `/home/xw27/agent/verl/recipe/fully_async_policy/agent_loop/partial_tool_agent_loop.py`
4. **tool_parser.py**: `/home/xw27/agent/verl/verl/experimental/agent_loop/tool_parser.py`
5. **retool.py**: `/home/xw27/agent/verl/recipe/retool/retool.py`


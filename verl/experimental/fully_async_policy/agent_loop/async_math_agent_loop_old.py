# Copyright 2025 Meituan Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import asyncio
import copy
import logging
import os
import re
from enum import Enum
from typing import Any, Optional
from uuid import uuid4

from verl.experimental.agent_loop.agent_loop import (
    AgentLoopBase,
    AgentLoopOutput,
    AsyncLLMServerManager,
    DictConfigWrap,
    register,
)
from verl.utils.profiler import simple_timer

# Import parallel_sandbox similar to agent_utils.py
try:
    from sandbox.local_sandbox import parallel_sandbox
except ImportError:
    # Fallback if sandbox is not available
    parallel_sandbox = None
    logging.warning("parallel_sandbox not available, tool execution will be disabled")

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

# Constants from agent_utils.py
MAX_LENGTH_TRUNCATE_CONTENT = 20000
ERROR_N_LINE = 1  # Number of error lines to show


def truncate_content(content: str, max_length: int = MAX_LENGTH_TRUNCATE_CONTENT) -> str:
    """Truncate content to max_length, keeping both ends."""
    if len(content) <= max_length:
        return content
    else:
        return (
            content[: max_length // 2]
            + f"\n..._This content has been truncated to stay below {max_length} characters_...\n"
            + content[-max_length // 2 :]
        )


class MathAgentData:
    """Encapsulates all state variables for the math agent loop."""

    def __init__(
        self,
        messages: list[dict[str, Any]],
        image_data: Any,
        metrics: dict[str, Any],
        request_id: str,
    ):
        self.messages = messages
        self.image_data = image_data
        self.metrics = metrics
        self.request_id = request_id

        # State variables
        self.prompt_ids: list[int] = []
        self.response_ids: list[int] = []
        self.response_mask: list[int] = []  # 1 for response tokens, 0 for prompt/tool result tokens
        self.response_logprobs: list[float] = []
        self.user_turns = 0
        self.assistant_turns = 0

        # Extra fields for dynamic addition
        self.extra_fields: dict[str, Any] = {}


class AgentState(Enum):
    """Agent state enum for state machine."""
    PENDING = "pending"
    GENERATING = "generating"
    PROCESSING_TOOLS = "processing_tools"
    TERMINATED = "terminated"


@register("async_math_agent")
class AsyncMathAgentLoop(AgentLoopBase):
    """
    Async math agent loop that adapts agent_utils.py approach for async_training.
    
    Key features:
    1. Uses prompt from config.data.prompt (from yaml)
    2. Uses regex to extract code from markdown blocks (```python ... ```) - no <tool_call> tags
    3. Executes code via parallel_sandbox (like agent_utils.py)
    4. Appends tool results directly as text tokens (not via chat template)
    5. Supports partial rollout (can interrupt and resume generation)
    
    Usage:
    - Set agent_loop.name="async_math_agent" in config
    - Set data.prompt in yaml (the system prompt with instructions)
    - Set data.append_final_answer_func=True if you want final_answer() function injected
    - Set data.mask_void_turns=True if you want to mask void turns
    """

    def __init__(
        self,
        trainer_config: DictConfigWrap,
        server_manager: AsyncLLMServerManager,
        tokenizer,
        processor=None,
        **kwargs,
    ):
        super().__init__(trainer_config, server_manager, tokenizer, processor, **kwargs)
        config = trainer_config.config

        # Get prompt from config (data.prompt in yaml)
        self.system_prompt_text = config.data.get("prompt", "")
        if not self.system_prompt_text:
            logger.warning("No prompt found in config.data.prompt, using empty prompt")

        # Multi-turn settings
        self.max_user_turns = config.actor_rollout_ref.rollout.multi_turn.get("max_user_turns", 5)
        self.max_assistant_turns = config.actor_rollout_ref.rollout.multi_turn.get("max_assistant_turns", 5)

        # Length limits
        self.prompt_length = config.actor_rollout_ref.rollout.prompt_length
        self.response_length = config.actor_rollout_ref.rollout.response_length
        self.max_obs_length = config.actor_rollout_ref.rollout.multi_turn.get("max_tool_response_length", 512)

        # Partial rollout support
        self.enable_partial_rollout = config.async_training.get("partial_rollout", False)

        # Tool execution settings
        self.append_final_answer_func = config.data.get("append_final_answer_func", False)
        self.mask_void_turns = config.data.get("mask_void_turns", False)
        
        # Sandbox timeout settings
        self.compile_timeout = config.data.get("compile_timeout", 1.0)
        self.run_timeout = config.data.get("run_timeout", 30.0)  # Default 30 seconds for math problems

        # Pattern for extracting code from markdown blocks
        self.code_pattern = re.compile(r"```(?:py|python)?\n(.*?)\n```", re.DOTALL)

        logger.info(f"[AsyncMathAgent] Initialized with prompt length={self.prompt_length}, response_length={self.response_length}")

    async def run(
        self, sampling_params: dict[str, Any], *, cancellation_event: asyncio.Event = None, **kwargs
    ) -> AgentLoopOutput:
        """
        Main entrance, supports interruption/recovery for partial rollout.

        Args:
            sampling_params: Sampling parameters
            cancellation_event: Cancellation signal
            **kwargs: Contains output (for recovery), raw_prompt, param_version, etc.

        Returns:
            AgentLoopOutput: Include the is_cancel flag
        """
        param_version = kwargs.get("param_version", 0)
        agent_data = None
        state = None

        # Check whether this is a partial task (resume from cancellation)
        output: Optional[AgentLoopOutput] = kwargs.get("output", None)
        if output and output.extra_fields.get("is_cancel", False):
            agent_data, state = self._restore_from_output(output)
            logger.info(f"[AsyncMathAgent] Resuming from {state.value}")
        else:
            if output and not output.extra_fields.get("is_cancel", False):
                # Completed, return directly
                return output

            agent_data = await self._init_agent_data(kwargs, param_version)
            state = AgentState.PENDING
            logger.info("[AsyncMathAgent] Start from scratch")

        # Run state machine
        state = await self._run_state_machine(agent_data, state, sampling_params, cancellation_event)

        # Build output
        if state == AgentState.TERMINATED:
            return self._build_completed_output(agent_data, param_version)
        else:
            # Build cancelled output
            return self._build_cancelled_output(agent_data, state)

    async def _init_agent_data(self, kwargs: dict, param_version: int) -> MathAgentData:
        """Initialize agent data from kwargs."""
        messages = list(kwargs["raw_prompt"])
        image_data = copy.deepcopy(kwargs.get("multi_modal_data", {}).get("image", None))
        metrics = {}
        request_id = uuid4().hex

        agent_data = MathAgentData(
            messages=messages,
            image_data=image_data,
            metrics=metrics,
            request_id=request_id,
        )

        # Additional param version record
        agent_data.extra_fields["param_version_start"] = param_version
        agent_data.extra_fields["param_version_end"] = param_version

        return agent_data

    def _restore_from_output(self, output: AgentLoopOutput) -> tuple[MathAgentData, AgentState]:
        """Restore MathAgentData and state from output."""
        agent_data = output.extra_fields.get("agent_data", None)
        agent_state_str = output.extra_fields.get("agent_state", None)
        if agent_data is None or agent_state_str is None:
            raise ValueError(f"Unexpected situation: agent_data is {agent_data}, agent_state is {agent_state_str}")
        # Convert string back to AgentState enum
        agent_state = AgentState(agent_state_str) if isinstance(agent_state_str, str) else agent_state_str
        return agent_data, agent_state

    async def _run_state_machine(
        self,
        agent_data: MathAgentData,
        state: AgentState,
        sampling_params: dict[str, Any],
        cancellation_event: asyncio.Event = None,
    ) -> AgentState:
        """State machine loop."""
        while state != AgentState.TERMINATED:
            if cancellation_event and cancellation_event.is_set():
                logger.info(f"[AsyncMathAgent] Cancellation detected. Interrupted before/at state: {state.value}")
                return state

            if state == AgentState.PENDING:
                state = await self._handle_pending_state(agent_data, sampling_params)
            elif state == AgentState.GENERATING:
                state = await self._handle_generating_state(agent_data, sampling_params)
            elif state == AgentState.PROCESSING_TOOLS:
                state = await self._handle_processing_tools_state(agent_data)
            else:
                logger.error(f"[AsyncMathAgent] Invalid state: {state}")
                return AgentState.TERMINATED

        return AgentState.TERMINATED

    async def _handle_pending_state(self, agent_data: MathAgentData, sampling_params: dict[str, Any]) -> AgentState:
        """Handle the pending state: prepare the prompt and start generation."""
        # Get the user question from messages
        user_content = ""
        for msg in agent_data.messages:
            if msg.get("role") == "user":
                user_content = msg.get("content", "")
                break

        # Format prompt: system_prompt + user_question
        full_prompt = self.system_prompt_text + user_content

        # Tokenize prompt
        agent_data.prompt_ids = await self.loop.run_in_executor(
            None,
            lambda: self.tokenizer.encode(full_prompt, add_special_tokens=True),
        )

        # Initialize masks
        # agent_data.response_mask = [0] * len(agent_data.prompt_ids)  # All prompt tokens
        # agent_data.info_mask = [1] * len(agent_data.prompt_ids)  # All normal tokens (no tool results yet)

        return AgentState.GENERATING

    async def _handle_generating_state(
        self, agent_data: MathAgentData, sampling_params: dict[str, Any], ignore_termination: bool = False
    ) -> AgentState:
        """Handle the generating state: generate model response and check for tool calls."""
        with simple_timer("generate_sequences", agent_data.metrics):
            # Partial rollout support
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
                    if log_probs:
                        agent_data.response_logprobs += log_probs
                    if not ignore_termination and len(agent_data.response_mask) >= self.response_length:
                        agent_data.assistant_turns += 1
                        return AgentState.TERMINATED
                    return AgentState.GENERATING
            else:
                # Original generate interface
                output = await self.server_manager.generate(
                    request_id=agent_data.request_id,
                    prompt_ids=agent_data.prompt_ids,
                    sampling_params=sampling_params,
                    image_data=agent_data.image_data,
                )
                response_ids = output.token_ids
                log_probs = output.log_probs

        agent_data.assistant_turns += 1
        agent_data.response_ids = response_ids
        agent_data.prompt_ids += agent_data.response_ids
        agent_data.response_mask += [1] * len(agent_data.response_ids)
        if log_probs:
            agent_data.response_logprobs += log_probs

        # Check termination conditions
        if not ignore_termination and len(agent_data.response_mask) >= self.response_length:
            return AgentState.TERMINATED
        if self.max_assistant_turns and agent_data.assistant_turns >= self.max_assistant_turns:
            return AgentState.TERMINATED
        if self.max_user_turns and agent_data.user_turns >= self.max_user_turns:
            return AgentState.TERMINATED

        # # Postprocess response: stop at code block (like agent_utils.py)
        # response_text = await self.loop.run_in_executor(
        #     None, lambda: self.tokenizer.decode(agent_data.response_ids, skip_special_tokens=True)
        # )

        # Drop responses after code block (like agent_utils.py _postprocess_responses)
        # # pattern = r"^(.*?)(```(?:py|python)?\n.*?\n```)"
        # match = self.code_pattern.search(response_text)
        # if match:
        #     # # Truncate response to end at code block
        #     # preceding_text = match.group(1).strip()
        #     # code_block = match.group(2).strip()
        #     # truncated_text = preceding_text + code_block
            
        #     # # Re-tokenize truncated response
        #     # truncated_ids = await self.loop.run_in_executor(
        #     #     None, lambda: self.tokenizer.encode(truncated_text, add_special_tokens=False)
        #     # )
            
        #     # # Update response_ids and related structures
        #     # # Remove old response tokens and add truncated ones
        #     # old_response_len = len(agent_data.response_ids)
        #     # agent_data.prompt_ids = agent_data.prompt_ids[:-old_response_len] + truncated_ids
        #     # agent_data.response_ids = truncated_ids
        #     # # Update response_mask
        #     # agent_data.response_mask = agent_data.response_mask[:-old_response_len] + [1] * len(truncated_ids)
            
        #     # # Code found, need to execute
        #     return AgentState.PROCESSING_TOOLS
        # elif "\\boxed{" in response_text:
        #     # Final answer found, terminate
        #     return AgentState.TERMINATED
        # else:
        #     # No code, no answer - terminate (void turn)
        #     return AgentState.TERMINATED
        return AgentState.PROCESSING_TOOLS

    async def _handle_processing_tools_state(self, agent_data: MathAgentData) -> AgentState:
        """Handle the processing tools state: execute code and append results."""
        # Decode response to get text
        response_text = await self.loop.run_in_executor(
            None, lambda: self.tokenizer.decode(agent_data.response_ids, skip_special_tokens=True)
        )
        # Check for final answer in response
        if "\\boxed{" in response_text:
            # Already has answer, terminate
            return AgentState.TERMINATED
        # Extract code using regex (like agent_utils.py)
        match = self.code_pattern.search(response_text)
        if not match:
            # No code found, should not reach here
            return AgentState.GENERATING

        code = match.group(1).strip()
        # print(f"code: {code}")
        

        # Prepare code for execution
        if self.append_final_answer_func:
            code = (
                """
def final_answer(result):
    print(f"\\\\boxed{{{result}}}")

"""
                + code
            )

        # Execute code via parallel_sandbox
        with simple_timer("tool_calls", agent_data.metrics):
                try:
                    sandbox_success, sandbox_stdout, sandbox_stderr = await parallel_sandbox(
                        [code], 
                        num_processes=1,
                        compile_timeout=self.compile_timeout,
                        run_timeout=self.run_timeout
                    )

                    success = sandbox_success[0] if sandbox_success else False
                    stdout = str(sandbox_stdout[0]) if sandbox_stdout else ""
                    stderr = str(sandbox_stderr[0]) if sandbox_stderr else ""
                    # Format tool result (like agent_utils.py)
                    # print(f"stdout: {stdout}")
                    # print(f"stderr: {stderr}")
                    # print(f"success: {success}")
                    if len(stderr) > 0:
                        stderr_lines = stderr.splitlines()
                        truncated_stderr = truncate_content(
                            "\n".join(stderr_lines[-ERROR_N_LINE :]), max_length=512
                        )
                        tool_result = f"\nCode execution result: {truncated_stderr}\n"
                    elif len(stdout) > 0:
                        truncated_stdout = truncate_content(stdout, max_length=512)
                        tool_result = f"\nCode execution result: {truncated_stdout}\n"
                    else:
                        if not success:
                            tool_result = "\nCode execution result: interpreter timeout\n"
                        else:
                            tool_result = "\nCode execution result: \n"

                    # Check if final answer is in stdout
                    if "\\boxed{" in stdout:
                        # Final answer found, will terminate after appending result
                        pass

                except Exception as e:
                    logger.error(f"Error executing code: {e}")
                    tool_result = f"\nCode execution result: Error: {str(e)}\n"
        # Tokenize tool result and append to prompt_ids
        tool_result_ids = await self.loop.run_in_executor(
            None,
            lambda: self.tokenizer.encode(tool_result, add_special_tokens=False),
        )
        # print(f"tool_result_ids: {tool_result_ids}")
        # print(f"tool_result: {tool_result}")
        # Truncate if too long
        # if len(tool_result_ids) > self.max_obs_length:
        #     tool_result_ids = tool_result_ids[: self.max_obs_length]
        #     logger.warning(f"Tool result too long, truncated to {self.max_obs_length} tokens")

        # Append tool result to prompt_ids
        agent_data.prompt_ids += tool_result_ids
        agent_data.response_mask += [0] * len(tool_result_ids)  # Tool results are not response tokens
        if agent_data.response_logprobs:
            agent_data.response_logprobs += [0.0] * len(tool_result_ids)

        # # Check if we've exceeded response length
        if len(agent_data.response_mask) >= self.response_length:
            return AgentState.TERMINATED

        agent_data.user_turns += 1
        return AgentState.GENERATING

    def _build_completed_output(self, agent_data: MathAgentData, param_version: int) -> AgentLoopOutput:
        """Build completed output."""
        # Separate prompt and response based on response_mask
        # Similar to partial_tool_agent_loop: response_ids are the last len(response_mask) tokens
        # where response_mask[i] == 1 indicates response tokens
        response_ids = agent_data.prompt_ids[-len(agent_data.response_mask) :]
        prompt_ids = agent_data.prompt_ids[: len(agent_data.prompt_ids) - len(agent_data.response_mask)]

        # Ensure we don't exceed response_length
        response_ids = response_ids[: self.response_length]
        response_mask = agent_data.response_mask[: self.response_length]

        multi_modal_data = {"image": agent_data.image_data} if agent_data.image_data is not None else {}

        output = AgentLoopOutput(
            prompt_ids=prompt_ids,
            response_ids=response_ids,
            response_mask=response_mask,
            multi_modal_data=multi_modal_data,
            response_logprobs=agent_data.response_logprobs[: self.response_length]
            if agent_data.response_logprobs
            else None,
            num_turns=agent_data.user_turns + agent_data.assistant_turns + 1,
            metrics=agent_data.metrics,
            extra_fields={},
        )

        output.extra_fields.update(
            {
                "is_cancel": False,
                "param_version_start": agent_data.extra_fields["param_version_start"],
                "param_version_end": param_version,
            }
        )

        return output

    def _build_cancelled_output(self, agent_data: MathAgentData, state: AgentState) -> AgentLoopOutput:
        """Build cancelled output for partial rollout."""
        return AgentLoopOutput(
            prompt_ids=[],
            response_ids=[],
            response_mask=[],
            multi_modal_data={},
            response_logprobs=None,
            num_turns=0,
            metrics=agent_data.metrics,
            extra_fields={
                "is_cancel": True,
                "agent_data": agent_data,
                "agent_state": state.value,  # Store as string value
            },
        )


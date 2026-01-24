set -x

# ======================== GPU auto selection ========================
GPU_LIST=(4 5 7 6)  # <<<------  which GPUs to use, directly fill here
# Automatically concatenate CUDA_VISIBLE_DEVICES according to GPU_LIST
CUDA_VISIBLE_DEVICES=$(IFS=, ; echo "${GPU_LIST[*]}")
export CUDA_VISIBLE_DEVICES
echo "Using CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
# Automatically detect the number of n_gpus_per_node
NUM_GPUS=${#GPU_LIST[@]}
echo "Detected ${NUM_GPUS} GPUs for this run"

# source ~/anaconda3/etc/profile.d/conda.sh
source ~/miniconda3/etc/profile.d/conda.sh
cd ~/ARLArena_Async
conda activate async_agentrl_science
# ray stop
export VLLM_USE_V1=1

# ================= data/model =================
train_files=["/home/ec2-user/ARLArena_Async/verl/experimental/fully_async_policy/dataset/simplelr_math_35/train_new.parquet"]
test_files=["/home/ec2-user/ARLArena_Async/verl/experimental/fully_async_policy/dataset/simplelr_math_35/aime.parquet","/home/ec2-user/ARLArena_Async/verl/experimental/fully_async_policy/dataset/simplelr_math_35/aime25.parquet"]
model_path=Qwen/Qwen3-4B-Base

# dapo_math_17k=BytedTsinghua-SIA/DAPO-Math-17k
# aime_2024=Maxwell-Jia/AIME_2024
# aime_2025=yentinglin/aime_2025

# train_files="['$dapo_math_17k']"
# test_files="['$aime_2025','$aime_2024']"

# tool
tool_config_path=verl/experimental/fully_async_policy/config/sandbox_fusion_tool_config.yaml
custom_dataset_path=verl/experimental/fully_async_policy/utils/rl_dataset/rl_dataset.py
reward_path=verl/experimental/fully_async_policy/utils/reward_score/hf_math_verify.py

# wandb / tensorboard
project_name=async_math_agent
experiment_name=qwen3_4b_async_math_aws_dynamicFalse_filterFalse_temp10
default_local_dir=~/ARLArena_Async/output/outputs_$experiment_name
rollout_data_dir=~/ARLArena_Async/output/rollout_data_$experiment_name
# ================= algorithm =================
adv_estimator=grpo

use_kl_in_reward=False
kl_coef=0.0
use_kl_loss=False
kl_loss_coef=0.0

clip_ratio_low=0.2
clip_ratio_high=0.28

max_turns=5
max_prompt_length=8192
max_response_length=4096
max_tokens=4096
prompt_window_size=8192
# response_length_per_turn=2048
actor_lr=1e-6

# ================= perfomance =================
infer_tp=1 # vllm
train_sp=1 # train
fsdp_size=2 # train
offload=True

actor_max_token_len_per_gpu=$(( (max_prompt_length + max_response_length) * 2 ))
log_prob_max_token_len_per_gpu=$(( actor_max_token_len_per_gpu * 4 ))

# ================= async policy =================
rollout_name="vllm"
rollout_mode="async"

NNODES=${NNODES:-1}
NGPUS_PER_NODE=$NUM_GPUS
n_gpus_rollout=$((NUM_GPUS/2))
n_gpus_training=$((NGPUS_PER_NODE - n_gpus_rollout))
gpu_memory_utilization=0.8

train_batch_size=0
ppo_mini_batch_size=128
gen_prompt_bsz=1
n_resp_per_prompt=5
n_resp_per_prompt_val=4
total_rollout_steps=50000000
test_freq=10
staleness_threshold=0.5
trigger_parameter_sync_step=4
require_batches=1
partial_rollout=True

enable_overlong_buffer=False
overlong_buffer_len=0
overlong_penalty_factor=0.0

ignore_termination=True

remove_extra_void_turn_filter=False
dynamic_filter=False
mask_void_turns=False

export WANDB_PROMPT_VERSION="async_math_agent"
export WANDB_PROJECT="${WANDB_PROMPT_VERSION}"
WANDB_API_KEY="09286f9b4dcf8784b832ad623eb07a6d5541f59a" # Modify your wandb key
# Login to WandB (if API key is provided)
if [ "$WANDB_API_KEY" != "" ]; then
    wandb login --relogin $WANDB_API_KEY
    mkdir -p wandb/${project_name}/${experiment_name}
    SAVE_PATH=wandb/${project_name}/${experiment_name}
    export WANDB_DIR=${SAVE_PATH}
fi
# ======================== start ray ========================
# RAY_TMP=~/ARLArena/outputs2
# # rm -rf $RAY_TMP
# mkdir -p $RAY_TMP
# export RAY_TMPDIR="$RAY_TMP"
# export TMPDIR="$RAY_TMP"
unset RAY_TMPDIR
unset TMPDIR
# ======================== log file ========================
timestamp=$(date +%Y%m%d_%H%M%S)
log_file="/home/xw27/agent/verl/output/fully_async_policy/output/${experiment_name}_${timestamp}.log"
mkdir -p $(dirname $log_file)
echo "Logging stdout/stderr to: $log_file"

PYTHONUNBUFFERED=1 python3 -m verl.experimental.fully_async_policy.fully_async_main \
    --config-path config \
    --config-name fully_async_ppo_trainer_math \
    algorithm.adv_estimator=$adv_estimator \
    algorithm.use_kl_in_reward=$use_kl_in_reward \
    algorithm.kl_ctrl.kl_coef=$kl_coef \
    data.train_files=$train_files \
    data.val_files=$test_files \
    data.return_raw_chat=True \
    data.train_batch_size=$train_batch_size \
    data.max_prompt_length=$max_prompt_length \
    data.max_response_length=$max_response_length \
    data.prompt_window_size=$prompt_window_size \
    data.filter_overlong_prompts=True \
    data.truncation='error' \
    data.custom_cls.path=$custom_dataset_path \
    data.custom_cls.name=RLCustomPromptDataset \
    actor_rollout_ref.hybrid_engine=False \
    actor_rollout_ref.model.path=$model_path \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.use_kl_loss=$use_kl_loss \
    actor_rollout_ref.actor.kl_loss_coef=$kl_loss_coef \
    actor_rollout_ref.actor.clip_ratio_low=$clip_ratio_low \
    actor_rollout_ref.actor.clip_ratio_high=$clip_ratio_high \
    actor_rollout_ref.actor.clip_ratio_c=10.0 \
    actor_rollout_ref.actor.optim.lr=$actor_lr \
    actor_rollout_ref.actor.use_dynamic_bsz=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=$ppo_mini_batch_size \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=$actor_max_token_len_per_gpu \
    actor_rollout_ref.actor.strategy=fsdp2 \
    critic.strategy=fsdp2 \
    actor_rollout_ref.actor.fsdp_config.fsdp_size=${fsdp_size} \
    actor_rollout_ref.actor.ulysses_sequence_parallel_size=$train_sp \
    actor_rollout_ref.actor.fsdp_config.param_offload=$offload \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=$offload \
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=$log_prob_max_token_len_per_gpu \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.mode=async \
    actor_rollout_ref.rollout.tensor_model_parallel_size=$infer_tp \
    actor_rollout_ref.rollout.multi_turn.enable=True \
    actor_rollout_ref.rollout.multi_turn.max_user_turns=$max_turns \
    actor_rollout_ref.rollout.multi_turn.max_assistant_turns=$max_turns \
    actor_rollout_ref.rollout.multi_turn.max_tool_response_length=512 \
    actor_rollout_ref.rollout.gpu_memory_utilization=$gpu_memory_utilization \
    actor_rollout_ref.rollout.n=$n_resp_per_prompt \
    actor_rollout_ref.rollout.val_kwargs.top_p=0.6 \
    actor_rollout_ref.rollout.val_kwargs.temperature=1.0 \
    actor_rollout_ref.rollout.val_kwargs.n=$n_resp_per_prompt_val \
    actor_rollout_ref.rollout.calculate_log_probs=True \
    trainer.logger=['console','wandb'] \
    trainer.project_name=$project_name \
    trainer.experiment_name=$experiment_name \
    trainer.val_before_train=False \
    trainer.log_val_generations=20 \
    trainer.save_freq=15 \
    trainer.default_local_dir=$default_local_dir \
    data.gen_batch_size=${gen_prompt_bsz} \
    trainer.nnodes=$NNODES \
    trainer.n_gpus_per_node=$n_gpus_training \
    rollout.nnodes=$NNODES \
    rollout.n_gpus_per_node=$n_gpus_rollout \
    rollout.total_rollout_steps=$total_rollout_steps \
    rollout.total_epochs=30 \
    rollout.test_freq=$test_freq \
    rollout.max_tokens=$max_tokens \
    async_training.staleness_threshold=$staleness_threshold \
    async_training.trigger_parameter_sync_step=$trigger_parameter_sync_step \
    async_training.require_batches=$require_batches \
    async_training.partial_rollout=$partial_rollout \
    async_training.use_rollout_log_probs=True \
    trainer.remove_extra_void_turn_filter=$remove_extra_void_turn_filter \
    data.mask_void_turns=$mask_void_turns \
    async_training.dynamic_filter=$dynamic_filter \
    reward_model.reward_manager=dapo \
    +reward_model.reward_kwargs.overlong_buffer_cfg.enable=${enable_overlong_buffer} \
    +reward_model.reward_kwargs.overlong_buffer_cfg.len=${overlong_buffer_len} \
    +reward_model.reward_kwargs.overlong_buffer_cfg.penalty_factor=${overlong_penalty_factor} \
    +reward_model.reward_kwargs.overlong_buffer_cfg.log=False \
    +reward_model.reward_kwargs.max_resp_len=${max_response_length} \
    trainer.rollout_data_dir=$rollout_data_dir 2>&1 | tee $log_file


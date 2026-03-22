#!/bin/bash

# Environment variables for performance tuning
export CUDA_DEVICE_MAX_CONNECTIONS=${CUDA_DEVICE_MAX_CONNECTIONS:-1}
#export LOG_LEVEL=${LOG_LEVEL:-INFO}
#export NCCL_IB_TIMEOUT=${NCCL_IB_TIMEOUT:-19}
#export NVTE_FWD_LAYERNORM_SM_MARGIN=${NVTE_FWD_LAYERNORM_SM_MARGIN:-16}
#export NVTE_BWD_LAYERNORM_SM_MARGIN=${NVTE_BWD_LAYERNORM_SM_MARGIN:-16}
#export NCCL_P2P_NET_CHUNKSIZE=${NCCL_P2P_NET_CHUNKSIZE:-2097152}
#export NCCL_AVOID_RECORD_STREAMS=${NCCL_AVOID_RECORD_STREAMS:-1}
export OMP_NUM_THREADS=4
export MUSA_VISIBLE_DEVICES='0,1,2,3,4,5,6,7'
export MUSA_EXECUTION_TIMEOUT=3000000
export MUSA_KERNEL_TIMEOUT=3200000
export ACCELERATOR_BACKEND="musa"
export MUSA_BLOCK_SCHEDULE_MODE=1
export MCCL_PROTOS=2
export MCCL_CHECK_POINTERS=0
export CUDA_DEVICE_MAX_CONNECTIONS=1
export MUSA_BLOCK_DISTRIBUTION_GRANULARITY=0
# 增加MCCL 环境变量
export MCCL_IB_QPS_PER_CONNECTION=16
export MCCL_IB_GID_INDEX=3
export MCCL_BUFFSIZE=20480000
export MCCL_IB_TIMEOUT=20
export MCCL_IB_RETRY_CNT=7
export MCCL_CROSS_NIC=1

# SFT data blend with weights
# Format: weight1 path1 weight2 path2 ...
export PYTHONPATH=/data/qiyuan/origin/Megatron-LM/:/data/3.3.5-fm-9g/megatron-lm-musa-patch/:$PYTHONPATH

HOME_DIR="/data/qiyuan"
MODEL_PATH="/data/qiyuan/"
DATA_PATH=${2:-"${HOME_DIR}/sft/bigmodel_sft_data"}
TOKENIZER_ARG="${HOME_DIR}/sft/bigmodel"
CHECKPOINT_PATH="$MODEL_PATH/checkpoints/bigmodel-megatron-ckpt-saved-v1"
#LOAD_PATH=${1:-"${HOME_DIR}/bigmodel-megatron-qy"}
LOAD_PATH="${HOME_DIR}/bigmodel-megatron-qy"
TENSORBOARD_LOGS_PATH=${3:-"tensorboard_logs/bigmodel_8b_sft"}

DATA_BLEND=(
    0.000416333 "${DATA_PATH}/humaneval_like_qa_250423_dedup_with_unit_test_pass_0shot_2x/humaneval_like_qa_250423_dedup_with_unit_test_pass_0shot_2x.jsonl"
    0.234556793 "${DATA_PATH}/mbpp_like_qa_250423_with_unit_test_pass_0shot_2x/mbpp_like_qa_250714_with_unit_test_pass_dedup_merged_from_leetcode_0shot_1x.jsonl"
    0.014737733 "${DATA_PATH}/math500_trainset_gen_rm_emoji_1x_new/math500_trainset_gen_rm_emoji_1x_new.jsonl"
    0.023592397 "${DATA_PATH}/sft_checked_code/sft_checked_code.jsonl"
    0.242214705 "${DATA_PATH}/sft_code/sft_code.jsonl" 0.272299805 "${DATA_PATH}/sft_math/sft_math.jsonl" 0.058842047 "${DATA_PATH}/sft_fries/sft_fries.jsonl"
    0.000163213 "${DATA_PATH}/sft_misc_tasks/sft_misc_tasks.jsonl"
    0.037414690 "${DATA_PATH}/sft_if/sft_if.jsonl"
    0.012056437 "${DATA_PATH}/gsm8k_gen_rm_emoji_1x/gsm8k_gen_rm_emoji_1x.jsonl"
    0.103705848 "${DATA_PATH}/ifeval_like/ifeval_like.jsonl"
)

# Create directories if they don't exist
mkdir -p "$(dirname "$CHECKPOINT_PATH")"
mkdir -p "$(dirname "$TENSORBOARD_LOGS_PATH")"

# Distributed training setup
GPUS_PER_NODE=8
NUM_NODES=4
MASTER_ADDR=10.18.31.34
MASTER_PORT=${MASTER_PORT:-60001}
NODE_RANK=${NODE_RANK:-$1}
WORLD_SIZE=$(($GPUS_PER_NODE*$NUM_NODES))

# Path to the pretrain_gpt.py script, assuming this script is run from the root of the Megatron-LM repository
PRETRAIN_SCRIPT_PATH="pretrain_gpt.py"

# Fixed model and training parameters
TP_SIZE=8
CP_SIZE=1
PP_SIZE=1
MICRO_BATCH_SIZE=8
GLOBAL_BATCH_SIZE=64
NUM_LAYERS=32
DTYPE="bf16"
SEQ_LENGTH=4096
MAX_POSITION_EMBEDDINGS=8192

# Data cache path (useful for both mock and real data)
DATA_CACHE_PATH="${PWD}/cache_bigmodel_sft"
mkdir -p "$DATA_CACHE_PATH"

DISTRIBUTED_ARGS=(
    --nproc_per_node $GPUS_PER_NODE
    --nnodes $NUM_NODES
    --node_rank $NODE_RANK
    --master_addr $MASTER_ADDR
    --master_port $MASTER_PORT
)

MODEL_ARGS=(
    --use-mcore-models
    --num-layers $NUM_LAYERS
    --hidden-size 4096
    --ffn-hidden-size 14336
    --num-attention-heads 32
    --group-query-attention
    --num-query-groups 8
    --kv-channels 128
    --seq-length $SEQ_LENGTH
    --max-position-embeddings $MAX_POSITION_EMBEDDINGS
    --position-embedding-type rope
    --rotary-base 1000000
    --rotary-percent 1.0
    --attention-dropout 0.0
    --hidden-dropout 0.0
    --swiglu
    --init-method-std 0.0134
    --attention-backend fused
    --normalization RMSNorm
    --untie-embeddings-and-output-weights
    --disable-bias-linear
    --recompute-granularity full
    --recompute-method uniform
    --recompute-num-layers 1
)

TRAINING_ARGS=(
    --micro-batch-size $MICRO_BATCH_SIZE
    --global-batch-size $GLOBAL_BATCH_SIZE
    --lr 1e-4
    --min-lr 1e-4
    --lr-decay-style constant
    --clip-grad 1.0
    --no-save-optim
    --weight-decay 0.1
    --adam-beta1 0.9
    --adam-beta2 0.95
    --bf16
    --grad-reduce-in-bf16
    --legacy-tokenizer
#    --cross-entropy-loss-fusion
    --calculate-per-token-loss
    --manual-gc
    --empty-unused-memory-level 2
    #--optimizer-cpu-offload
    --use-precision-aware-optimizer
    ##--exit-duration-in-mins 235
)

# Conditional arguments based on DTYPE (BF16)
DTYPE_ARGS=()
if [[ "$DTYPE" == "bf16" ]]; then
    DTYPE_ARGS+=(
        "--bf16"
    )
fi

DTYPE_ARGS=()
if [[ "$DTYPE" == "fp8" ]]; then
    DTYPE_ARGS+=(
        "--fp8-format hybrid"
        "--fp8-amax-history-len 1024"
        "--fp8-amax-compute-algo max"
        "--fp8-param-gather"
    )
fi
# Model parallelism arguments
MODEL_PARALLEL_ARGS=(
    --tensor-model-parallel-size $TP_SIZE
    --context-parallel-size $CP_SIZE
    --pipeline-model-parallel-size $PP_SIZE # Not explicitly set in bigmodel script options, assume 1 if not multi-node PP
    --sequence-parallel  # Always enable sequence parallelism with TP_SIZE=2
)

# Distributed Data Parallel (DDP) arguments
# From original script's ddp_args
DDP_ARGS=(
    --use-distributed-optimizer
#    --overlap-grad-reduce
#    --overlap-param-gather
)
TRAINING_ARGS+=("${DDP_ARGS[@]}")

# Data arguments for SFT
# SFT expects JSONL format with "messages" key containing list of {"role": "user/assistant", "content": "..."}
DATA_ARGS_LIST=(
    --data-path ${DATA_BLEND[@]}
    --tokenizer-type SFTTokenizer
    --tokenizer-model $TOKENIZER_ARG
    --data-cache-path ${DATA_CACHE_PATH}
    --split '98,2,0'
    --no-create-attention-mask-in-dataloader
    --no-mmap-bin-files
    --num-workers 1
    --vocab-size 128256
)

# SFT specific arguments
SFT_ARGS=(
    --sft
    --sft-tokenizer-prompt-format bigmodel
)

EVAL_AND_LOGGING_ARGS=(
    --log-interval 1
    --eval-iters 32
    --eval-interval 10000
    --save-interval 200
    --log-throughput
#    --profile
    --finetune
#    --profile-step-start 4
#    --profile-step-end 6
    --ckpt-format torch_dist
    --distributed-timeout-minutes 60
    --save "$CHECKPOINT_PATH"
    --load "$LOAD_PATH"
    --train-iters 1000
    --tensorboard-dir "$TENSORBOARD_LOGS_PATH"
)

# Ensure pretrain_gpt.py is found
if [ ! -f "$PRETRAIN_SCRIPT_PATH" ]; then
    echo "Error: pretrain_gpt.py not found at $PRETRAIN_SCRIPT_PATH"
    echo "Please ensure you are running this script from the root of the Megatron-LM repository, and pretrain_gpt.py is present."
    exit 1
fi

# Run the training command
torchrun ${DISTRIBUTED_ARGS[@]} \
    "$PRETRAIN_SCRIPT_PATH" \
    ${MODEL_ARGS[@]} \
    ${TRAINING_ARGS[@]} \
    ${DTYPE_ARGS[@]} \
    ${MODEL_PARALLEL_ARGS[@]} \
    ${DATA_ARGS_LIST[@]} \
    ${SFT_ARGS[@]} \
    ${EVAL_AND_LOGGING_ARGS[@]}

set +x

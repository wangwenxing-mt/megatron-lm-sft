export CUDA_VISIBLE_DEVICES=7
export PYTHONPATH="$(pwd):$PYTHONPATH"
python convert_llama3.py export \
    --hf-model /home/tsinghua/sa/models/Meta-Llama-3-8B \
    --megatron-path /home/tsinghua/sa/megatron-ckpt/llama3_8b/ \
    --hf-path /home/tsinghua/sa/models/hf_exports/llama3_8b_tp8 \


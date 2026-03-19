cd mega-ckpt/  

python convert_ckpt.py import \
    --hf-model /workspace/20260313/bigmodel \
    --megatron-path /workspace/20260313/bigmodel-megatron-ckpt/bigmodel \
    --torch-dtype bfloat16 \
    --device-map auto

cd -

## for 4 nodes sft
for i in 0 1 2 3; do
    cp -r /workspace/20260313/bigmodel-megatron-ckpt/bigmodel ./$i
done


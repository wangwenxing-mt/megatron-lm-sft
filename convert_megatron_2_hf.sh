## for 4 nodes sft
mkdir -p /workspace/20260313/bigmodel-megatron-ckpt-saved/merged/iter_0001000
for i in 0 1 2 3; do
    cp -rn $i/iter_0001000/. /workspace/20260313/bigmodel-megatron-ckpt-saved/merged/iter_0001000/
done

cd mega-ckpt/  

export PYTHONPATH="$(pwd):$PYTHONPATH"

python convert_ckpt.py export \
    --hf-model /workspace/20260313/bigmodel \
    --megatron-path /workspace/20260313/bigmodel-megatron-ckpt-saved/merged \
    --hf-path /workspace/20260313/bigmodel-hf-exports/bigmodel_tp8_4nodes/

cd -

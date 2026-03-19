# 测试流程

## 1 准备工作

### 环境安装

```bash
pip install transformers==4.57.3
pip install modelscope
pip install megatron-bridge==0.3.0 --no-deps

# 测试效果需要
git clone https://github.com/openai/human-eval
pip install -e human-eval
pip install -U opencompass
pip install -U lm-eval
```
其中 megatron-bridge 包仅用于权重转换过程，不需要安装其依赖，报错依赖不匹配问题可忽略，不影响使用。

### 模型及数据集下载

模型及数据已上传至 modelscope: https://modelscope.cn/models/MayDomine/bigmodel/files

```bash
# 自行修改
export MODEL_PATH=/workspace/20260313/
export DATA_PATH=/workspace/20260313/

modelscope download MayDomine/bigmodel --local_dir $MODEL_PATH/bigmodel

tar -zxvf $MODEL_PATH/bigmodel/data.tar.gz -C $DATA_PATH
```
hf 格式模型权重位于 `$MODEL_PATH/bigmodel`，数据集位于 `$DATA_PATH`。

### 代码准备

解压 `code.zip` 到 /workspace/20260313/Megatron-LM。


## 2 权重转换：HF 格式至 megatron(torch dist) 格式

提供了 HF 与 torch dist 格式双向转换的脚本，位于 `Megatron-LM/mega-ckpt/convert_ckpt.py`。

### 单机情况

单机情况下，代码会从 `run_multi_node_sft.sh` 脚本中指定的 `LOAD_PATH` 读取权重加载，训练保存的 ckpt 会存在 `CHECKPOINT_PATH` 中。

运行下面脚本实现 HF -> torch dist 转换，转换后的模型存在 `$MODEL_PATH/bigmodel-megatron-ckpt` 目录，这个目录是要传给脚本中的 `LOAD_PATH` 的：
```bash
cd mega-ckpt 

python convert_ckpt.py import \
    --hf-model $MODEL_PATH/bigmodel \
    --megatron-path $MODEL_PATH/bigmodel-megatron-ckpt \
    --torch-dtype bfloat16 \
    --device-map auto
```

### 四机情况

四机情况下，代码会默认从运行目录下面 load/save ckpt，每个 node_rank 分别在当前直接运行目录下面读取/创建以 node_rank 号命名的目录，所以相对于单机情况，额外做一步 cp。

示例代码参考 `convert_hf_2_megatron.sh`，下面是内容：

```bash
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

```

## 3 运行微调

四台机器上分别运行：

```bash
export MASTER_ADDR=xxxx
export MASTER_PORT=12312
export NODE_RANK=rank_of_this_node

bash run_multi_node_sft.sh $NODE_RANK
```

由于没给 eval 分数据，所以运行完会报错，不用管，保证 ckpt 存下来就行。

## 4 权重转换：megatron(torch dist) 格式至 HF 格式

opencompass 接受 hf 格式的权重，所以需要再转回去。

和上面的转换类似，同样使用 `Megatron-LM/mega-ckpt/convert_ckpt.py` 完成。下面命令的模型都存在 `/workspace/20260313/bigmodel-megatron-ckpt-saved`。

### 单机情况

```bash
python convert_ckpt.py export \
    --hf-model /workspace/20260313/bigmodel \
    --megatron-path /workspace/20260313/bigmodel-megatron-ckpt-saved/iter_0001000 \
    --hf-path /workspace/20260313/bigmodel-hf-exports/bigmodel_tp8/
```

### 四机情况

四机情况需要把四个 node 目录下面一共 32 个 rank 的权重拷到一个 merged 的目录下面，再运行脚本。

示例代码参考 `convert_megatron_2_hf.sh`，下面是内容：

```bash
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

```

## 5 效果测试

### humaneval

```bash
export HUMANEVAL_ALLOW_EXECUTE=1

python -m opencompass.cli.main \
    --datasets humaneval_gen \
    --hf-type chat \
    --hf-path "$MODEL_PATH" \
    --tokenizer-path "$MODEL_PATH" \
    --max-seq-len 4096 \
    --max-out-len 512 \
    --batch-size 16 \
    --debug
```
### mmlu

```bash
export HF_ENDPOINT=https://hf-mirror.com

lm_eval \
    --model hf \
    --model_args pretrained="$MODEL_PATH",trust_remote_code=True \
    --tasks mmlu \
    --limit 100 \
    --batch_size 16 \
    --num_fewshot 3 \
    --output_path ./eval_results
```
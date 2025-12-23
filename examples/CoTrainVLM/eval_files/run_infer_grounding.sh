#!/bin/bash
# Grounding 推理脚本

# 设置 Python 环境
export PATH="/data/lh/projects/envs/starVLA/bin:$PATH"
export LD_LIBRARY_PATH="/data/lh/projects/envs/starVLA/lib:$LD_LIBRARY_PATH"
export PYTHONPATH="/data/lh/project/starVLA:$PYTHONPATH"

# 网络代理 (如需要)
# bash /data/lh/clash-for-linux-backup/start.sh
# source /etc/profile.d/clash.sh
# proxy_on

# 验证环境
echo "========== 环境检查 =========="
echo "Python 路径: $(which python)"
echo "Python 版本: $(python --version)"
echo "=============================="

###########################################################################################
# === 配置参数 ===

# 模型checkpoint路径 (选择一个)
CHECKPOINT="/data/lh/project/starVLA/results/Checkpoints/unified_action_80dim_galaxea_agibot/checkpoints/steps_20000_pytorch_model.pt"
# CHECKPOINT="/data/lh/project/starVLA/results/Checkpoints/1211_starvla_qwenpi_single_node/checkpoints/steps_100000_pytorch_model.pt"

# 评估数据集 (grounding 验证集)
EVAL_JSONL="/data/linweifeng/data/2d_image/annotations_normalized/fineCopsRef_val_xyxy.jsonl"
# EVAL_JSONL="/data/linweifeng/data/2d_image/annotations_ready/Grefexp_xyxy.jsonl"

# 输出目录
OUTPUT_DIR="./grounding_eval_results"

# 评估样本数量
NUM_SAMPLES=20

###########################################################################################

mkdir -p ${OUTPUT_DIR}

# 运行评估
python /data/lh/project/starVLA/examples/CoTrainVLM/eval_files/infer_grounding.py \
    --checkpoint ${CHECKPOINT} \
    --eval_jsonl ${EVAL_JSONL} \
    --num_samples ${NUM_SAMPLES} \
    --output_dir ${OUTPUT_DIR}

echo "========== 评估完成 =========="
echo "结果保存在: ${OUTPUT_DIR}"


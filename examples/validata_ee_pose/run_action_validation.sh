#!/bin/bash
# Action Sampling Validation Script Runner
# 用于验证训练好的StarVLA模型的action采样质量

# 设置Python环境
export PATH="/data/lh/projects/envs/starVLA/bin:$PATH"
export LD_LIBRARY_PATH="/data/lh/projects/envs/starVLA/lib:$LD_LIBRARY_PATH"
export PYTHONPATH="/data/lh/project/starVLA:$PYTHONPATH"

# 检查环境
echo "========== 环境检查 =========="
echo "Python 路径: $(which python)"
echo "Python 版本: $(python --version)"
python -c "import torch; print(f'PyTorch 版本: {torch.__version__}'); print(f'CUDA 可用: {torch.cuda.is_available()}')"
echo "=============================="

# 默认参数
CHECKPOINT_PATH=${1:-"/data/lh/project/starVLA/results/Checkpoints/unified_action_80dim_galaxea_agibot/checkpoints/steps_20000_pytorch_model.pt"}
DATA_PATH=${2:-"/data/lh/data/galaxea/Make_Tea_20250624_002"}
TASK_IDX=${3:-0}
FRAME_IDX=${4:-500}
OUTPUT_DIR=${5:-"./action_validation_results"}
DEVICE=${6:-"cuda"}

# 创建输出目录
mkdir -p ${OUTPUT_DIR}

echo "======================================="
echo "Action Sampling Validation"
echo "======================================="
echo "Checkpoint: ${CHECKPOINT_PATH}"
echo "Data Path: ${DATA_PATH}"
echo "Task Index: ${TASK_IDX}"
echo "Frame Index: ${FRAME_IDX}"
echo "Output Directory: ${OUTPUT_DIR}"
echo "Device: ${DEVICE}"
echo "======================================="

# 检查checkpoint是否存在
if [ ! -d "${CHECKPOINT_PATH}" ] && [ ! -f "${CHECKPOINT_PATH}" ]; then
    echo "错误: Checkpoint路径不存在: ${CHECKPOINT_PATH}"
    echo "请检查路径是否正确"
    exit 1
fi

# 检查数据路径是否存在
if [ ! -d "${DATA_PATH}" ]; then
    echo "错误: 数据路径不存在: ${DATA_PATH}"
    echo "请检查路径是否正确"
    exit 1
fi

# 运行验证脚本
python validate_action_sampling.py \
    --checkpoint ${CHECKPOINT_PATH} \
    --data_path ${DATA_PATH} \
    --task_idx ${TASK_IDX} \
    --frame_idx ${FRAME_IDX} \
    --output_dir ${OUTPUT_DIR} \
    --device ${DEVICE}

echo "验证完成！结果保存在: ${OUTPUT_DIR}"

#!/bin/bash
# 多机多卡训练脚本 - Unified Action Space
# 使用 accelerate launch 进行多机多卡训练
# 云端服务器会自动设置环境变量：WORLD_SIZE, RANK, MASTER_ADDR, MASTER_PORT
# 直接运行此脚本即可，无需手动配置

# 设置 Python 环境（关键！）
export PATH="/data/lh/projects/envs/starVLA/bin:$PATH"
export LD_LIBRARY_PATH="/data/lh/projects/envs/starVLA/lib:$LD_LIBRARY_PATH"
export PYTHONPATH="/data/lh/project/starVLA:$PYTHONPATH"  # 添加项目根目录到 PYTHONPATH

# bash /data/lh/clash-for-linux-backup/start.sh

# source /etc/profile.d/clash.sh

# proxy_on

export WANDB_API_KEY="0f46f05b89b1a32af9b4553b24e56f2300f02a01"

# 抑制 urllib3 的 SSL 警告
export PYTHONWARNINGS="ignore::urllib3.exceptions.InsecureRequestWarning"

# 验证环境
echo "========== 环境检查 =========="
echo "Python 路径: $(which python)"
echo "Python 版本: $(python --version)"
python -c "import torch; print(f'PyTorch 版本: {torch.__version__}'); print(f'CUDA 可用: {torch.cuda.is_available()}')"
python -c "import accelerate; print(f'Accelerate 版本: {accelerate.__version__}')"
echo "=============================="

# 用于通信检查和容错
export NCCL_BLOCKING_WAIT=1
export NCCL_ASYNC_ERROR_HANDLING=1
export NCCL_TIMEOUT=1800  # 超时设置为 30 分钟 (单位: seconds)

# 数据加载优化
export OMP_NUM_THREADS=2  # 降低以减少与DataLoader worker的竞争
export MKL_NUM_THREADS=2  # MKL线程数
export CUDA_LAUNCH_BLOCKING=0  # 异步CUDA操作
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True  # 优化显存分配

###########################################################################################
# === Configuration for Unified Action Space Training ===
Framework_name=QwenPI
freeze_module_list=''
base_vlm=/data/lh/projects/starVLA/model/Qwen3-VL-4B-Instruct
config_yaml=./examples/CoTrainVLM/train_files/starvla_cotrain_unified.yaml

# 使用 unified_galaxea_agibot 混合数据集（或 galaxea_all / agibot_all）
# data_root_dir 在 mixtures.py 中的每个数据集条目已有指定
data_mix=galaxea_all

run_root_dir=./results/Checkpoints
run_id=unified_action_80dim_galaxea_agibot_add_ceph_multinode
vlm_data=3eed_drone,3eed_quad,3eed_waymo,mono3Drefer,pixmo_cap_qa,grefexp_xyxy,fineCopsRef_train_xyxy,gres_xyxy,refcocojia_xyxy,refcoco_xyxy,refcocog_xyxy
# === End of configuration ===
###########################################################################################

###########################################################################################
# === 多机多卡配置（从云端服务器自动设置的环境变量读取） ===
# 云端服务器会自动设置以下环境变量：
#   WORLD_SIZE: 总节点数
#   RANK: 当前节点编号（0为主节点，1,2,3...为其他节点）
#   MASTER_ADDR: 主节点IP地址
#   MASTER_PORT: 主节点端口
#   每个节点默认8个GPU（可通过 GPUS_PER_NODE 环境变量覆盖）

GPUS_PER_NODE=${GPUS_PER_NODE:-8}  # 每个节点的GPU数，默认8

# 从环境变量读取多机配置
NUM_MACHINES=${WORLD_SIZE}          # 总节点数
MACHINE_RANK=${RANK}                # 当前节点编号
MAIN_PROCESS_IP=${MASTER_ADDR}      # 主节点IP地址
MAIN_PROCESS_PORT=${MASTER_PORT:-29500}  # 主节点端口，默认29500

# 检查必需的环境变量
if [ -z "${NUM_MACHINES}" ]; then
  echo "错误: 未设置 WORLD_SIZE 环境变量（总节点数）"
  exit 1
fi

if [ -z "${MACHINE_RANK}" ]; then
  echo "错误: 未设置 RANK 环境变量（当前节点编号）"
  exit 1
fi

if [ -z "${MAIN_PROCESS_IP}" ]; then
  echo "错误: 未设置 MASTER_ADDR 环境变量（主节点IP地址）"
  exit 1
fi

# 计算总进程数
TOTAL_GPUS=$((NUM_MACHINES * GPUS_PER_NODE))

echo "========== 多机多卡训练配置 =========="
echo "总节点数 (WORLD_SIZE): ${NUM_MACHINES}"
echo "当前节点编号 (RANK): ${MACHINE_RANK}"
echo "每个节点GPU数: ${GPUS_PER_NODE}"
echo "总GPU数: ${TOTAL_GPUS}"
echo "主节点地址 (MASTER_ADDR): ${MAIN_PROCESS_IP}"
echo "主节点端口 (MASTER_PORT): ${MAIN_PROCESS_PORT}"
echo "======================================"
###########################################################################################

# export WANDB_MODE=disabled

output_dir=${run_root_dir}/${run_id}
mkdir -p ${output_dir}
# mv this script to the output dir
cp $0 ${output_dir}/

# 注意：action_dim 和 state_dim 在配置文件中已经设置为80
# 以支持 unified action space

# 多机多卡启动命令（使用云端服务器自动设置的环境变量）
accelerate launch \
  --config_file starVLA/config/deepseeds/deepspeed_zero2.yaml \
  --main_process_ip ${MAIN_PROCESS_IP} \
  --main_process_port ${MAIN_PROCESS_PORT} \
  --machine_rank ${MACHINE_RANK} \
  --num_machines ${NUM_MACHINES} \
  --num_processes ${TOTAL_GPUS} \
  starVLA/training/train_starvla_cotrain.py \
  --config_yaml ${config_yaml} \
  --framework.name ${Framework_name} \
  --framework.qwenvl.base_vlm ${base_vlm} \
  --datasets.vla_data.data_mix ${data_mix} \
  --datasets.vla_data.per_device_batch_size 2 \
  --datasets.vlm_data.per_device_batch_size 2 \
  --trainer.vla_data.video_backend torchvision_av \
  --trainer.freeze_modules "${freeze_module_list}" \
  --trainer.max_train_steps 1000000 \
  --trainer.save_interval 10000 \
  --trainer.logging_frequency 10 \
  --trainer.eval_interval 100000 \
  --run_root_dir ${run_root_dir} \
  --run_id ${run_id} \
  --wandb_project starVLA_Unified_Cotrain \
  --wandb_entity 1223-hh-hh-hh
  # --is_debug True

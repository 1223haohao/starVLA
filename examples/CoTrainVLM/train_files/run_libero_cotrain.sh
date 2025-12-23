# 设置 Python 环境（关键！）
export PATH="/data/lh/projects/envs/starVLA/bin:$PATH"
export LD_LIBRARY_PATH="/data/lh/projects/envs/starVLA/lib:$LD_LIBRARY_PATH"
export PYTHONPATH="/data/lh/project/starVLA:$PYTHONPATH"  # 添加项目根目录到 PYTHONPATH

bash /data/lh/clash-for-linux-backup/start.sh

source /etc/profile.d/clash.sh

proxy_on

export WANDB_API_KEY="0f46f05b89b1a32af9b4553b24e56f2300f02a01"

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
export NCCL_TIMEOUT=1000  # 超时设置为 1 小时 (单位: seconds)

# 数据加载优化
export OMP_NUM_THREADS=2  # 降低以减少与DataLoader worker的竞争
export MKL_NUM_THREADS=2  # MKL线程数
export CUDA_LAUNCH_BLOCKING=0  # 异步CUDA操作
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True  # 优化显存分配

###########################################################################################
# === Please modify the following paths according to your environment ===
Framework_name=QwenPI
freeze_module_list='action_model'
base_vlm=/data/lh/projects/starVLA/model/Qwen3-VL-4B-Instruct
config_yaml=./examples/CoTrainVLM/train_files/starvla_cotrain_libero.yaml
libero_data_root=/data/lh/projects/starVLA/dataset
data_mix=libero_all
run_root_dir=./results/Checkpoints
run_id=1211_starvla_qwenpi_single_node_lr1e-5_normed_data
vlm_data=3eed_drone,3eed_quad,3eed_waymo,mono3Drefer,pixmo_cap_qa,grefexp_xyxy,fineCopsRef_train_xyxy,gres_xyxy,refcocojia_xyxy,refcoco_xyxy,refcocog_xyxy
# === End of environment variable configuration ===
###########################################################################################


# export WANDB_MODE=disabled

output_dir=${run_root_dir}/${run_id}
mkdir -p ${output_dir}
# mv this script to the output dir
cp $0 ${output_dir}/


accelerate launch \
  --config_file starVLA/config/deepseeds/deepspeed_zero2.yaml \
  --num_processes 8 \
  starVLA/training/train_starvla_cotrain.py \
  --config_yaml ${config_yaml} \
  --framework.name ${Framework_name} \
  --framework.qwenvl.base_vlm ${base_vlm} \
  --datasets.vla_data.data_root_dir ${libero_data_root}\
  --datasets.vla_data.data_mix ${data_mix} \
  --datasets.vla_data.per_device_batch_size 2 \
  --datasets.vlm_data.per_device_batch_size 2 \
  --trainer.vla_data.video_backend torchvision_av \
  --trainer.freeze_modules ${freeze_module_list} \
  --trainer.max_train_steps 100000 \
  --trainer.save_interval 10000 \
  --trainer.logging_frequency 10 \
  --trainer.eval_interval 1000 \
  --run_root_dir ${run_root_dir} \
  --run_id ${run_id} \
  --wandb_project starVLA_Cotrain \
  --wandb_entity jinhuiye \
  # --is_debug True



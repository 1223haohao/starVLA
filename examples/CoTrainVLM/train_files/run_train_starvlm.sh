# 设置 Python 环境（关键！）
export PATH="/data/lh/vla_projects/envs/starVLA/bin:$PATH"
export LD_LIBRARY_PATH="/data/lh/vla_projects/envs/starVLA/lib:$LD_LIBRARY_PATH"
export PYTHONPATH="/data/lh/vla_projects/starVLA:$PYTHONPATH"  # 添加项目根目录到 PYTHONPATH

# bash /data/lh/clash-for-linux-backup/start.sh

# source /etc/profile.d/clash.sh

# proxy_on

# export no_proxy="localhost,127.0.0.1,.sensecoreapi-oss.cn,aoss-internal.cn-sh-01b.sensecoreapi-oss.cn"
# export NO_PROXY="localhost,127.0.0.1,.sensecoreapi-oss.cn,aoss-internal.cn-sh-01b.sensecoreapi-oss.cn"


# ==================== 代理设置 (从 Clash 切换为 Xray) ====================

# 1. 定义 Xray 路径和配置
XRAY_ROOT="/data/zhaoganlong/xray"
XRAY_BIN="$XRAY_ROOT/xray"
XRAY_CONFIG="$XRAY_ROOT/config/us0.01.json"

# 2. 后台启动 Xray
# 使用 nohup 防止终端断开导致代理关闭，日志输出到 /dev/null 或指定文件
echo "正在启动 Xray..."
nohup $XRAY_BIN -c $XRAY_CONFIG > /dev/null 2>&1 &
XRAY_PID=$!
echo "Xray 已启动, PID: $XRAY_PID"

# 可选：脚本退出时自动关闭 Xray 进程，防止残留（如果希望代理一直跑，可以注释掉下面这行）
trap "kill $XRAY_PID" EXIT

# 3. 设置代理环境变量
# !!! 注意：请检查 us0.01.json 中的 "inbounds" -> "port" 字段 !!!
# 这里假设 HTTP/Mixed 端口为 10809 (Xray 常见默认值)，如果是 socks 端口通常是 10808
PROXY_HOST="127.0.0.1"
PROXY_PORT="10808" 

export http_proxy="http://${PROXY_HOST}:${PROXY_PORT}"
export https_proxy="http://${PROXY_HOST}:${PROXY_PORT}"
# 如果你的 config 明确区分了 socks 端口，可以单独设置 all_proxy
# export all_proxy="socks5://${PROXY_HOST}:10808"

export no_proxy="localhost,127.0.0.1,.sensecoreapi-oss.cn,aoss-internal.cn-sh-01b.sensecoreapi-oss.cn"
export NO_PROXY="localhost,127.0.0.1,.sensecoreapi-oss.cn,aoss-internal.cn-sh-01b.sensecoreapi-oss.cn"

echo "代理已设置: http://${PROXY_HOST}:${PROXY_PORT}"
# =======================================================================


# export WANDB_API_KEY="0f46f05b89b1a32af9b4553b24e56f2300f02a01"
export WANDB_API_KEY="22bb2095aa8746fdba7b98d646b2417af6bb6513"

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
base_vlm=/data/lh/vla_projects/starVLA/model/Qwen3-VL-4B-Instruct
config_yaml=./examples/CoTrainVLM/train_files/starvla_cotrain_libero.yaml
run_root_dir=./results/Checkpoints
run_id=1211_starvla_qwenpi_single_node_lr1e-5_normed_data
# vlm_data=3eed_drone,3eed_quad,3eed_waymo,mono3Drefer,pixmo_cap_qa,grefexp_xyxy,fineCopsRef_train_xyxy,gres_xyxy,refcocojia_xyxy,refcoco_xyxy,refcocog_xyxy
vlm_data=embspatial_bench_qwen,embspatial_sft_qwen,lrv_400k
# ,llava_665k,llava_onevision_all
# ,vqav2,sensenova_si_800k,spacer_151k,robo2vlm_1_mcq,spatial_ssrl_81k,robopoint_1432k,pixmo_points,coco_detection_specific_train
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
  starVLA/training/train_starvlm.py \
  --config_yaml ${config_yaml} \
  --framework.name ${Framework_name} \
  --framework.qwenvl.base_vlm ${base_vlm} \
  --datasets.vlm_data.dataset_use ${vlm_data} \
  --trainer.freeze_modules ${freeze_module_list} \
  --trainer.max_train_steps 100000 \
  --trainer.save_interval 10000 \
  --trainer.logging_frequency 10 \
  --trainer.eval_interval 10000 \
  --run_root_dir ${run_root_dir} \
  --run_id ${run_id} \
  --wandb_project starVLA \
  --wandb_entity zhaoganlong
  # --is_debug True



import os
import re

from pathlib import Path

# You can add multimodal datasets here and register a short nickname to ${data_dict}.
# The data format should follow the general multimodal VLM format, for example:
# https://github.com/QwenLM/Qwen2.5-VL/blob/main/qwen-vl-finetune/README.md

json_root = f"./playground/Datasets/LLaVA-OneVision-COCO/llava_jsons"
image_root = f"./playground/Datasets/LLaVA-OneVision-COCO/images"

Grefexp_xyxy_json_root = f"/data/linweifeng/data/2d_image/annotations_normalized"

grefexp_xyxy = {
    "annotation_path": f"{Grefexp_xyxy_json_root}/Grefexp_xyxy.jsonl",
    "data_path": ""
}

fineCopsRef_train_xyxy_json_root = f"/data/linweifeng/data/2d_image/annotations_normalized"

fineCopsRef_train_xyxy = {
    "annotation_path": f"{fineCopsRef_train_xyxy_json_root}/fineCopsRef_train_xyxy.jsonl",
    "data_path": "",
}

fineCopsRef_val_xyxy_json_root = f"/data/linweifeng/data/2d_image/annotations_normalized"
fineCopsRef_val_xyxy = {
    "annotation_path": f"{fineCopsRef_val_xyxy_json_root}/fineCopsRef_val_xyxy.jsonl",
    "data_path": "",
}

gres_xyxy_json_root = f"/data/linweifeng/data/2d_image/annotations_normalized"
gres_xyxy = {
    "annotation_path": f"{gres_xyxy_json_root}/gres_xyxy.jsonl",
    "data_path": "",
}

refcocojia_xyxy_json_root = f"/data/linweifeng/data/2d_image/annotations_normalized"
refcocojia_xyxy = {
    "annotation_path": f"{refcocojia_xyxy_json_root}/refcoco+_xyxy.jsonl",
    "data_path": "",
}

refcoco_xyxy_json_root = f"/data/linweifeng/data/2d_image/annotations_normalized"
refcoco_xyxy = {
    "annotation_path": f"{refcoco_xyxy_json_root}/refcoco_xyxy.jsonl",
    "data_path": "",
}

refcocog_xyxy_json_root = f"/data/linweifeng/data/2d_image/annotations_normalized"
refcocog_xyxy = {
    "annotation_path": f"{refcocog_xyxy_json_root}/refcocog_xyxy.jsonl",
    "data_path": "",
}

# Additional 2D image datasets
xyxy_json_root = f"/data/linweifeng/data/2d_image/annotations_normalized"

LVIS_DAM_l1_xyxy = {
    "annotation_path": f"{xyxy_json_root}/LVIS_DAM_l1_xyxy.jsonl",
    "data_path": "",
}

LVIS_DAM_l2_xyxy = {
    "annotation_path": f"{xyxy_json_root}/LVIS_DAM_l2_xyxy.jsonl",
    "data_path": "",
}

Mapillary_DAM_l1_xyxy = {
    "annotation_path": f"{xyxy_json_root}/Mapillary_DAM_l1_xyxy.jsonl",
    "data_path": "",
}

Mapillary_DAM_l2_xyxy = {
    "annotation_path": f"{xyxy_json_root}/Mapillary_DAM_l2_xyxy.jsonl",
    "data_path": "",
}

OpenImages_DAM_l1_xyxy = {
    "annotation_path": f"{xyxy_json_root}/OpenImages_DAM_l1_xyxy.jsonl",
    "data_path": "",
}

OpenImages_DAM_l2_xyxy = {
    "annotation_path": f"{xyxy_json_root}/OpenImages_DAM_l2_xyxy.jsonl",
    "data_path": "",
}

PACO_DAM_l1_xyxy = {
    "annotation_path": f"{xyxy_json_root}/PACO_DAM_l1_xyxy.jsonl",
    "data_path": "",
}

PACO_DAM_l2_xyxy = {
    "annotation_path": f"{xyxy_json_root}/PACO_DAM_l2_xyxy.jsonl",
    "data_path": "",
}

RefDrone_train_xyxy = {
    "annotation_path": f"{xyxy_json_root}/RefDrone_train_xyxy.jsonl",
    "data_path": "",
}

RefText_xyxy = {
    "annotation_path": f"{xyxy_json_root}/RefText_xyxy.jsonl",
    "data_path": "",
}

SA_1B_DAM_l1_xyxy = {
    "annotation_path": f"{xyxy_json_root}/SA-1B_DAM_l1_xyxy.jsonl",
    "data_path": "",
}

SA_1B_DAM_l2_xyxy = {
    "annotation_path": f"{xyxy_json_root}/SA-1B_DAM_l2_xyxy.jsonl",
    "data_path": "",
}

sk_vg_xyxy = {
    "annotation_path": f"{xyxy_json_root}/sk-vg_xyxy.jsonl",
    "data_path": "",
}

v3det_l1_xyxy = {
    "annotation_path": f"{xyxy_json_root}/v3det_l1_xyxy.jsonl",
    "data_path": "",
}

v3det_l2_xyxy = {
    "annotation_path": f"{xyxy_json_root}/v3det_l2_xyxy.jsonl",
    "data_path": "",
}

vg_xyxy = {
    "annotation_path": f"{xyxy_json_root}/vg_xyxy.jsonl",
    "data_path": "",
}

_3eed_drone_json_root = f"/data/linweifeng/data/3d_data/annotations_ready"
_3eed_drone = {
    "annotation_path": f"{_3eed_drone_json_root}/3eed_drone.jsonl",
    "data_path": "",
}

_3eed_quad_json_root = f"/data/linweifeng/data/3d_data/annotations_ready"
_3eed_quad = {
    "annotation_path": f"{_3eed_quad_json_root}/3eed_quad.jsonl",
    "data_path": "",
}

_3eed_waymo_json_root = f"/data/linweifeng/data/3d_data/annotations_ready"
_3eed_waymo = {
    "annotation_path": f"{_3eed_waymo_json_root}/3eed_waymo.jsonl",
    "data_path": "",
}

_mono3Drefer_json_root = f"/data/linweifeng/data/3d_data/annotations_ready"
_mono3Drefer = {
    "annotation_path": f"{_mono3Drefer_json_root}/mono3Drefer.jsonl",
    "data_path": "",
}

sunRefer_json_root = f"/data/linweifeng/data/3d_data/annotations_ready"
sunRefer = {
    "annotation_path": f"{sunRefer_json_root}/sunRefer.jsonl",
    "data_path": "",
}


# Ceph storage configurations for EmbSpatial datasets
EMBSPATIAL_CEPH_BUCKET = "perception-dataset"
EMBSPATIAL_CEPH_PREFIX = "EmbSpatial-Bench/"
EMBSPATIAL_CEPH_ACCESS_KEY = os.getenv("OSS_ACCESS_KEY_ID", "0199760D10E17B7EB3930977C2D0CBB7")
EMBSPATIAL_CEPH_SECRET_KEY = os.getenv("OSS_SECRET_ACCESS_KEY", "0199760D10E17B70BEF378E921BA7B2F")
EMBSPATIAL_CEPH_ENDPOINT = os.getenv("OSS_ENDPOINT", "aoss-internal.cn-sh-01b.sensecoreapi-oss.cn")

embspatial_bench_qwen = {
    "annotation_path": f"{EMBSPATIAL_CEPH_PREFIX}embspatial_bench_qwen.json",
    "data_path": f"{EMBSPATIAL_CEPH_PREFIX}",  # Base prefix for Ceph storage
    "storage_type": "ceph",
    "ceph_config": {
        "bucket": EMBSPATIAL_CEPH_BUCKET,
        "endpoint": EMBSPATIAL_CEPH_ENDPOINT,
        "access_key": EMBSPATIAL_CEPH_ACCESS_KEY,
        "secret_key": EMBSPATIAL_CEPH_SECRET_KEY,
        "verify_ssl": False,  # Disable SSL verification for internal endpoint
    }
}

embspatial_sft_qwen = {
    "annotation_path": f"{EMBSPATIAL_CEPH_PREFIX}embspatial_sft_qwen.json",
    "data_path": f"{EMBSPATIAL_CEPH_PREFIX}",  # Base prefix for Ceph storage
    "storage_type": "ceph",
    "ceph_config": {
        "bucket": EMBSPATIAL_CEPH_BUCKET,
        "endpoint": EMBSPATIAL_CEPH_ENDPOINT,
        "access_key": EMBSPATIAL_CEPH_ACCESS_KEY,
        "secret_key": EMBSPATIAL_CEPH_SECRET_KEY,
        "verify_ssl": False,  # Disable SSL verification for internal endpoint
    }
}

# LLaVA-OneVision-Data dataset with Ceph storage (merged from 89 subsets, ~3.9M samples)
llava_onevision_all = {
    "annotation_path": "LLaVA-OneVision-Data/llava_onevision_all.jsonl",
    "data_path": "",  # image path already includes full prefix (LLaVA-OneVision-Data/Converted/)
    "storage_type": "ceph",
    "ceph_config": {
        "bucket": EMBSPATIAL_CEPH_BUCKET,
        "endpoint": EMBSPATIAL_CEPH_ENDPOINT,
        "access_key": EMBSPATIAL_CEPH_ACCESS_KEY,
        "secret_key": EMBSPATIAL_CEPH_SECRET_KEY,
        "verify_ssl": False,
    }
}


SHAREGPT4V_COCO = {
    "annotation_path": f"{json_root}/sharegpt4v_coco.json",
    "data_path": f"{image_root}/",
}

# Pixmo cap-qa dataset with Ceph storage
pixmo_cap_qa = {
    "annotation_path": "pixmo/pixmo-cap-qa/llavajson.jsonl",
    "data_path": "",  # image path already includes full prefix
    "storage_type": "ceph",
    "ceph_config": {
        "bucket": EMBSPATIAL_CEPH_BUCKET,
        "endpoint": EMBSPATIAL_CEPH_ENDPOINT,
        "access_key": EMBSPATIAL_CEPH_ACCESS_KEY,
        "secret_key": EMBSPATIAL_CEPH_SECRET_KEY,
        "verify_ssl": False,
    }
}

# LRV-400K dataset with Ceph storage
lrv_400k = {
    "annotation_path": "LRV-400K/llava_lrv400k_train.json",
    "data_path": "LRV-400K/",
    "storage_type": "ceph",
    "ceph_config": {
        "bucket": EMBSPATIAL_CEPH_BUCKET,
        "endpoint": EMBSPATIAL_CEPH_ENDPOINT,
        "access_key": EMBSPATIAL_CEPH_ACCESS_KEY,
        "secret_key": EMBSPATIAL_CEPH_SECRET_KEY,
        "verify_ssl": False,
    }
}

# LLaVA-665K dataset with Ceph storage
llava_665k = {
    "annotation_path": "LLaVA-665K/LLaVA-Instruct-150K/llava_v1_5_mix665k.json",
    "data_path": "LLaVA-665K/",
    "storage_type": "ceph",
    "ceph_config": {
        "bucket": EMBSPATIAL_CEPH_BUCKET,
        "endpoint": EMBSPATIAL_CEPH_ENDPOINT,
        "access_key": EMBSPATIAL_CEPH_ACCESS_KEY,
        "secret_key": EMBSPATIAL_CEPH_SECRET_KEY,
        "verify_ssl": False,
    }
}

# VQAv2 dataset with Ceph storage
vqav2 = {
    "annotation_path": "VQAv2/llava_vqav2_train.json",
    "data_path": "VQAv2/",
    "storage_type": "ceph",
    "ceph_config": {
        "bucket": EMBSPATIAL_CEPH_BUCKET,
        "endpoint": EMBSPATIAL_CEPH_ENDPOINT,
        "access_key": EMBSPATIAL_CEPH_ACCESS_KEY,
        "secret_key": EMBSPATIAL_CEPH_SECRET_KEY,
        "verify_ssl": False,
    }
}

# Pixmo ask-model-anything dataset with Ceph storage
pixmo_ask_model_anything = {
    "annotation_path": "pixmo/pixmo-ask-model-anything/llavajson.jsonl",
    "data_path": "",  # image path already includes full prefix
    "storage_type": "ceph",
    "ceph_config": {
        "bucket": EMBSPATIAL_CEPH_BUCKET,
        "endpoint": EMBSPATIAL_CEPH_ENDPOINT,
        "access_key": EMBSPATIAL_CEPH_ACCESS_KEY,
        "secret_key": EMBSPATIAL_CEPH_SECRET_KEY,
        "verify_ssl": False,
    }
}

# Pixmo cap dataset with Ceph storage
pixmo_cap = {
    "annotation_path": "pixmo/pixmo-cap/llavajson.jsonl",
    "data_path": "",  # image path already includes full prefix
    "storage_type": "ceph",
    "ceph_config": {
        "bucket": EMBSPATIAL_CEPH_BUCKET,
        "endpoint": EMBSPATIAL_CEPH_ENDPOINT,
        "access_key": EMBSPATIAL_CEPH_ACCESS_KEY,
        "secret_key": EMBSPATIAL_CEPH_SECRET_KEY,
        "verify_ssl": False,
    }
}

# Pixmo points dataset with Ceph storage
pixmo_points = {
    "annotation_path": "pixmo/pixmo-points/pixmo_qwen.json",
    "data_path": "pixmo/pixmo-points/",
    "storage_type": "ceph",
    "ceph_config": {
        "bucket": EMBSPATIAL_CEPH_BUCKET,
        "endpoint": EMBSPATIAL_CEPH_ENDPOINT,
        "access_key": EMBSPATIAL_CEPH_ACCESS_KEY,
        "secret_key": EMBSPATIAL_CEPH_SECRET_KEY,
        "verify_ssl": False,
    }
}

# Pixmo point-explanations dataset with Ceph storage
pixmo_point_explanations = {
    "annotation_path": "pixmo/pixmo-point-explanations/llavajson.jsonl",
    "data_path": "",  # image path already includes full prefix
    "storage_type": "ceph",
    "ceph_config": {
        "bucket": EMBSPATIAL_CEPH_BUCKET,
        "endpoint": EMBSPATIAL_CEPH_ENDPOINT,
        "access_key": EMBSPATIAL_CEPH_ACCESS_KEY,
        "secret_key": EMBSPATIAL_CEPH_SECRET_KEY,
        "verify_ssl": False,
    }
}

# COCO datasets with Ceph storage
coco_caption_train = {
    "annotation_path": "COCO/qwen3_training_data/coco_caption_train.json",
    "data_path": "COCO/",
    "storage_type": "ceph",
    "ceph_config": {
        "bucket": EMBSPATIAL_CEPH_BUCKET,
        "endpoint": EMBSPATIAL_CEPH_ENDPOINT,
        "access_key": EMBSPATIAL_CEPH_ACCESS_KEY,
        "secret_key": EMBSPATIAL_CEPH_SECRET_KEY,
        "verify_ssl": False,
    }
}

coco_caption_val = {
    "annotation_path": "COCO/qwen3_training_data/coco_caption_val.json",
    "data_path": "COCO/",
    "storage_type": "ceph",
    "ceph_config": {
        "bucket": EMBSPATIAL_CEPH_BUCKET,
        "endpoint": EMBSPATIAL_CEPH_ENDPOINT,
        "access_key": EMBSPATIAL_CEPH_ACCESS_KEY,
        "secret_key": EMBSPATIAL_CEPH_SECRET_KEY,
        "verify_ssl": False,
    }
}

coco_detection_general_train = {
    "annotation_path": "COCO/qwen3_training_data/coco_detection_general_train.json",
    "data_path": "COCO/",
    "storage_type": "ceph",
    "ceph_config": {
        "bucket": EMBSPATIAL_CEPH_BUCKET,
        "endpoint": EMBSPATIAL_CEPH_ENDPOINT,
        "access_key": EMBSPATIAL_CEPH_ACCESS_KEY,
        "secret_key": EMBSPATIAL_CEPH_SECRET_KEY,
        "verify_ssl": False,
    }
}

coco_detection_general_val = {
    "annotation_path": "COCO/qwen3_training_data/coco_detection_general_val.json",
    "data_path": "COCO/",
    "storage_type": "ceph",
    "ceph_config": {
        "bucket": EMBSPATIAL_CEPH_BUCKET,
        "endpoint": EMBSPATIAL_CEPH_ENDPOINT,
        "access_key": EMBSPATIAL_CEPH_ACCESS_KEY,
        "secret_key": EMBSPATIAL_CEPH_SECRET_KEY,
        "verify_ssl": False,
    }
}

coco_detection_specific_train = {
    "annotation_path": "COCO/qwen3_training_data/coco_detection_specific_train.json",
    "data_path": "COCO/",
    "storage_type": "ceph",
    "ceph_config": {
        "bucket": EMBSPATIAL_CEPH_BUCKET,
        "endpoint": EMBSPATIAL_CEPH_ENDPOINT,
        "access_key": EMBSPATIAL_CEPH_ACCESS_KEY,
        "secret_key": EMBSPATIAL_CEPH_SECRET_KEY,
        "verify_ssl": False,
    }
}

coco_detection_specific_val = {
    "annotation_path": "COCO/qwen3_training_data/coco_detection_specific_val.json",
    "data_path": "COCO/",
    "storage_type": "ceph",
    "ceph_config": {
        "bucket": EMBSPATIAL_CEPH_BUCKET,
        "endpoint": EMBSPATIAL_CEPH_ENDPOINT,
        "access_key": EMBSPATIAL_CEPH_ACCESS_KEY,
        "secret_key": EMBSPATIAL_CEPH_SECRET_KEY,
        "verify_ssl": False,
    }
}

# SenseNova-SI-800K dataset with Ceph storage
sensenova_si_800k = {
    "annotation_path": "SenseNova-SI-800K/SenseNova-SI-800K.jsonl",
    "data_path": "SenseNova-SI-800K/",
    "storage_type": "ceph",
    "ceph_config": {
        "bucket": EMBSPATIAL_CEPH_BUCKET,
        "endpoint": EMBSPATIAL_CEPH_ENDPOINT,
        "access_key": EMBSPATIAL_CEPH_ACCESS_KEY,
        "secret_key": EMBSPATIAL_CEPH_SECRET_KEY,
        "verify_ssl": False,
    }
}

# SpaceR-151k dataset with Ceph storage
spacer_151k = {
    "annotation_path": "SpaceR-151k/llava_spacer_mix.json",
    "data_path": "SpaceR-151k/",  # annotation path includes SpaceR-151k/, need to prefix again for Ceph structure
    "storage_type": "ceph",
    "ceph_config": {
        "bucket": EMBSPATIAL_CEPH_BUCKET,
        "endpoint": EMBSPATIAL_CEPH_ENDPOINT,
        "access_key": EMBSPATIAL_CEPH_ACCESS_KEY,
        "secret_key": EMBSPATIAL_CEPH_SECRET_KEY,
        "verify_ssl": False,
    }
}

# RefSpatial 2D datasets with Ceph storage
refspatial_2d_choice = {
    "annotation_path": "RefSpatial/2D/choice_qa_qwen3vl.json",
    "data_path": "RefSpatial/2D/image/RefSpatial/2D/image_v1/",
    "storage_type": "ceph",
    "ceph_config": {
        "bucket": EMBSPATIAL_CEPH_BUCKET,
        "endpoint": EMBSPATIAL_CEPH_ENDPOINT,
        "access_key": EMBSPATIAL_CEPH_ACCESS_KEY,
        "secret_key": EMBSPATIAL_CEPH_SECRET_KEY,
        "verify_ssl": False,
    }
}

refspatial_2d_reasoning = {
    "annotation_path": "RefSpatial/2D/reasoning_template_qa_qwen3vl.json",
    "data_path": "RefSpatial/2D/image/RefSpatial/2D/image_v1/",
    "storage_type": "ceph",
    "ceph_config": {
        "bucket": EMBSPATIAL_CEPH_BUCKET,
        "endpoint": EMBSPATIAL_CEPH_ENDPOINT,
        "access_key": EMBSPATIAL_CEPH_ACCESS_KEY,
        "secret_key": EMBSPATIAL_CEPH_SECRET_KEY,
        "verify_ssl": False,
    }
}

# RefSpatial 3D datasets with Ceph storage
refspatial_3d_choice = {
    "annotation_path": "RefSpatial/3D/choice_qa_qwen3vl.json",
    "data_path": "RefSpatial/3D/image/RefSpatial/3D/image/",
    "storage_type": "ceph",
    "ceph_config": {
        "bucket": EMBSPATIAL_CEPH_BUCKET,
        "endpoint": EMBSPATIAL_CEPH_ENDPOINT,
        "access_key": EMBSPATIAL_CEPH_ACCESS_KEY,
        "secret_key": EMBSPATIAL_CEPH_SECRET_KEY,
        "verify_ssl": False,
    }
}

refspatial_3d_multi_view = {
    "annotation_path": "RefSpatial/3D/multi_view_qa_qwen3vl.json",
    "data_path": "RefSpatial/3D/image_multi_view/RefSpatial/3D/image_multi_view/",
    "storage_type": "ceph",
    "ceph_config": {
        "bucket": EMBSPATIAL_CEPH_BUCKET,
        "endpoint": EMBSPATIAL_CEPH_ENDPOINT,
        "access_key": EMBSPATIAL_CEPH_ACCESS_KEY,
        "secret_key": EMBSPATIAL_CEPH_SECRET_KEY,
        "verify_ssl": False,
    }
}

refspatial_3d_reasoning = {
    "annotation_path": "RefSpatial/3D/reasoning_template_qa_qwen3vl.json",
    "data_path": "RefSpatial/3D/image/RefSpatial/3D/image/",
    "storage_type": "ceph",
    "ceph_config": {
        "bucket": EMBSPATIAL_CEPH_BUCKET,
        "endpoint": EMBSPATIAL_CEPH_ENDPOINT,
        "access_key": EMBSPATIAL_CEPH_ACCESS_KEY,
        "secret_key": EMBSPATIAL_CEPH_SECRET_KEY,
        "verify_ssl": False,
    }
}

refspatial_3d_vacant = {
    "annotation_path": "RefSpatial/3D/vacant_qa_qwen3vl.json",
    "data_path": "RefSpatial/3D/image/RefSpatial/3D/image/",
    "storage_type": "ceph",
    "ceph_config": {
        "bucket": EMBSPATIAL_CEPH_BUCKET,
        "endpoint": EMBSPATIAL_CEPH_ENDPOINT,
        "access_key": EMBSPATIAL_CEPH_ACCESS_KEY,
        "secret_key": EMBSPATIAL_CEPH_SECRET_KEY,
        "verify_ssl": False,
    }
}

refspatial_3d_visual_choice = {
    "annotation_path": "RefSpatial/3D/visual_choice_qa_qwen3vl.json",
    "data_path": "RefSpatial/3D/image_visual_choice/RefSpatial/3D/image_visual_choice/",
    "storage_type": "ceph",
    "ceph_config": {
        "bucket": EMBSPATIAL_CEPH_BUCKET,
        "endpoint": EMBSPATIAL_CEPH_ENDPOINT,
        "access_key": EMBSPATIAL_CEPH_ACCESS_KEY,
        "secret_key": EMBSPATIAL_CEPH_SECRET_KEY,
        "verify_ssl": False,
    }
}

# Robo2VLM-1 datasets with Ceph storage
robo2vlm_1_plain = {
    "annotation_path": "Robo2VLM-1/robo2vlm_plain.json",
    "data_path": "",  # image path already includes full prefix
    "storage_type": "ceph",
    "ceph_config": {
        "bucket": EMBSPATIAL_CEPH_BUCKET,
        "endpoint": EMBSPATIAL_CEPH_ENDPOINT,
        "access_key": EMBSPATIAL_CEPH_ACCESS_KEY,
        "secret_key": EMBSPATIAL_CEPH_SECRET_KEY,
        "verify_ssl": False,
    }
}

robo2vlm_1_mcq = {
    "annotation_path": "Robo2VLM-1/robo2vlm_mcq.json",
    "data_path": "",  # image path already includes full prefix
    "storage_type": "ceph",
    "ceph_config": {
        "bucket": EMBSPATIAL_CEPH_BUCKET,
        "endpoint": EMBSPATIAL_CEPH_ENDPOINT,
        "access_key": EMBSPATIAL_CEPH_ACCESS_KEY,
        "secret_key": EMBSPATIAL_CEPH_SECRET_KEY,
        "verify_ssl": False,
    }
}

# Spatial-SSRL-81k dataset with Ceph storage
spatial_ssrl_81k = {
    "annotation_path": "Spatial-SSRL-81k/spatial_ssrl_llava.json",
    "data_path": "Spatial-SSRL-81k/images/",
    "storage_type": "ceph",
    "ceph_config": {
        "bucket": EMBSPATIAL_CEPH_BUCKET,
        "endpoint": EMBSPATIAL_CEPH_ENDPOINT,
        "access_key": EMBSPATIAL_CEPH_ACCESS_KEY,
        "secret_key": EMBSPATIAL_CEPH_SECRET_KEY,
        "verify_ssl": False,
    }
}

# VQASynth-SpaceLLaVA datasets with Ceph storage
vqasynth_spacellava_train = {
    "annotation_path": "vqasynth_spacellava/llava_train.json",
    "data_path": "",  # image path already includes full prefix
    "storage_type": "ceph",
    "ceph_config": {
        "bucket": EMBSPATIAL_CEPH_BUCKET,
        "endpoint": EMBSPATIAL_CEPH_ENDPOINT,
        "access_key": EMBSPATIAL_CEPH_ACCESS_KEY,
        "secret_key": EMBSPATIAL_CEPH_SECRET_KEY,
        "verify_ssl": False,
    }
}

vqasynth_spacellava_test = {
    "annotation_path": "vqasynth_spacellava/llava_test.json",
    "data_path": "",  # image path already includes full prefix
    "storage_type": "ceph",
    "ceph_config": {
        "bucket": EMBSPATIAL_CEPH_BUCKET,
        "endpoint": EMBSPATIAL_CEPH_ENDPOINT,
        "access_key": EMBSPATIAL_CEPH_ACCESS_KEY,
        "secret_key": EMBSPATIAL_CEPH_SECRET_KEY,
        "verify_ssl": False,
    }
}

# RoboPoint dataset with Ceph storage
robopoint_1432k = {
    "annotation_path": "robopoint-data/robopoint_1432k_qwen3vl.json",
    "data_path": "robopoint-data/images/",
    "storage_type": "ceph",
    "ceph_config": {
        "bucket": EMBSPATIAL_CEPH_BUCKET,
        "endpoint": EMBSPATIAL_CEPH_ENDPOINT,
        "access_key": EMBSPATIAL_CEPH_ACCESS_KEY,
        "secret_key": EMBSPATIAL_CEPH_SECRET_KEY,
        "verify_ssl": False,
    }
}

data_dict = {
    "sharegpt4v_coco": SHAREGPT4V_COCO,
    "pixmo_cap_qa": pixmo_cap_qa,
    "lrv_400k": lrv_400k,
    "llava_665k": llava_665k,
    "vqav2": vqav2,
    "pixmo_ask_model_anything": pixmo_ask_model_anything,
    "pixmo_cap": pixmo_cap,
    "pixmo_points": pixmo_points,
    "pixmo_point_explanations": pixmo_point_explanations,
    "coco_caption_train": coco_caption_train,
    "coco_caption_val": coco_caption_val,
    "coco_detection_general_train": coco_detection_general_train,
    "coco_detection_general_val": coco_detection_general_val,
    "coco_detection_specific_train": coco_detection_specific_train,
    "coco_detection_specific_val": coco_detection_specific_val,
    "sensenova_si_800k": sensenova_si_800k,
    "spacer_151k": spacer_151k,
    "refspatial_2d_choice": refspatial_2d_choice,
    "refspatial_2d_reasoning": refspatial_2d_reasoning,
    "refspatial_3d_choice": refspatial_3d_choice,
    "refspatial_3d_multi_view": refspatial_3d_multi_view,
    "refspatial_3d_reasoning": refspatial_3d_reasoning,
    "refspatial_3d_vacant": refspatial_3d_vacant,
    "refspatial_3d_visual_choice": refspatial_3d_visual_choice,
    "robo2vlm_1_plain": robo2vlm_1_plain,
    "robo2vlm_1_mcq": robo2vlm_1_mcq,
    "spatial_ssrl_81k": spatial_ssrl_81k,
    "vqasynth_spacellava_train": vqasynth_spacellava_train,
    "vqasynth_spacellava_test": vqasynth_spacellava_test,
    "robopoint_1432k": robopoint_1432k,
    "grefexp_xyxy": grefexp_xyxy,
    "fineCopsRef_train_xyxy": fineCopsRef_train_xyxy,
    "fineCopsRef_val_xyxy": fineCopsRef_val_xyxy,
    "gres_xyxy": gres_xyxy,
    "refcocojia_xyxy": refcocojia_xyxy,
    "refcoco_xyxy": refcoco_xyxy,
    "refcocog_xyxy": refcocog_xyxy,
    "LVIS_DAM_l1_xyxy": LVIS_DAM_l1_xyxy,
    "LVIS_DAM_l2_xyxy": LVIS_DAM_l2_xyxy,
    "Mapillary_DAM_l1_xyxy": Mapillary_DAM_l1_xyxy,
    "Mapillary_DAM_l2_xyxy": Mapillary_DAM_l2_xyxy,
    "OpenImages_DAM_l1_xyxy": OpenImages_DAM_l1_xyxy,
    "OpenImages_DAM_l2_xyxy": OpenImages_DAM_l2_xyxy,
    "PACO_DAM_l1_xyxy": PACO_DAM_l1_xyxy,
    "PACO_DAM_l2_xyxy": PACO_DAM_l2_xyxy,
    "RefDrone_train_xyxy": RefDrone_train_xyxy,
    "RefText_xyxy": RefText_xyxy,
    "SA_1B_DAM_l1_xyxy": SA_1B_DAM_l1_xyxy,
    "SA_1B_DAM_l2_xyxy": SA_1B_DAM_l2_xyxy,
    "sk_vg_xyxy": sk_vg_xyxy,
    "v3det_l1_xyxy": v3det_l1_xyxy,
    "v3det_l2_xyxy": v3det_l2_xyxy,
    "vg_xyxy": vg_xyxy,
    "3eed_drone": _3eed_drone,
    "3eed_quad": _3eed_quad,
    "3eed_waymo": _3eed_waymo,
    "mono3Drefer": _mono3Drefer,
    "sunRefer": sunRefer,
    "embspatial_bench_qwen": embspatial_bench_qwen,
    "embspatial_sft_qwen": embspatial_sft_qwen,
    "llava_onevision_all": llava_onevision_all,
}

def parse_sampling_rate(dataset_name):
    match = re.search(r"%(\d+)$", dataset_name)
    if match:
        return int(match.group(1)) / 100.0
    return 1.0

def data_list(dataset_names):
    if dataset_names == ["all"]:
        dataset_names = list(data_dict.keys())
    config_list = []
    for dataset_name in dataset_names:
        sampling_rate = parse_sampling_rate(dataset_name)
        dataset_name = re.sub(r"%(\d+)$", "", dataset_name)
        if dataset_name in data_dict.keys():
            config = data_dict[dataset_name].copy()
            config["sampling_rate"] = sampling_rate
            config_list.append(config)
        else:
            raise ValueError(f"do not find {dataset_name}")
    return config_list

if __name__ == "__main__":
    print(data_list)
    

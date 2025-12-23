import os
import re

from pathlib import Path

# You can add multimodal datasets here and register a short nickname to ${data_dict}.
# The data format should follow the general multimodal VLM format, for example:
# https://github.com/QwenLM/Qwen2.5-VL/blob/main/qwen-vl-finetune/README.md

json_root = f"./playground/Datasets/LLaVA-OneVision-COCO/llava_jsons"
image_root = f"./playground/Datasets/LLaVA-OneVision-COCO/images"

pixmo_cap_qa_json_root = f"/data/zhaoganlong/dataset/pixmo/pixmo-cap-qa"
pixmo_cap_qa_image_root = f"/data/zhaoganlong/dataset"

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


SHAREGPT4V_COCO = {
    "annotation_path": f"{json_root}/sharegpt4v_coco.json",
    "data_path": f"{image_root}/",
}

pixmo_cap_qa = {
    "annotation_path": f"{pixmo_cap_qa_json_root}/llavajson.jsonl",
    "data_path": f"{pixmo_cap_qa_image_root}/",
}

data_dict = {
    "sharegpt4v_coco": SHAREGPT4V_COCO,
    "pixmo_cap_qa": pixmo_cap_qa,
    "grefexp_xyxy": grefexp_xyxy,
    "fineCopsRef_train_xyxy": fineCopsRef_train_xyxy,
    "fineCopsRef_val_xyxy": fineCopsRef_val_xyxy,
    "gres_xyxy": gres_xyxy,
    "refcocojia_xyxy": refcocojia_xyxy,
    "refcoco_xyxy": refcoco_xyxy,
    "refcocog_xyxy": refcocog_xyxy,
    "3eed_drone": _3eed_drone,
    "3eed_quad": _3eed_quad,
    "3eed_waymo": _3eed_waymo,
    "mono3Drefer": _mono3Drefer,
    "embspatial_bench_qwen": embspatial_bench_qwen,
    "embspatial_sft_qwen": embspatial_sft_qwen,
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
    

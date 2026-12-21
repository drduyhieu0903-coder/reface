"""
Module Quan Ly & Luu Tru Cau Hinh Tuy Chinh Nguoi Dung (Persistent User Settings Manager)
Luu tru toan bo tham so trich xuat video, chia nho giai phau da giac, texture atlas
va kich thuoc chuan kep ArUco (Tran 30mm va Ma 15mm) xuong tep JSON cuc bo de tai su dung lau dai.
"""

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

CONFIG_DIR = Path(__file__).resolve().parent.parent / "config"
CONFIG_FILE = CONFIG_DIR / "user_settings.json"

DEFAULT_SYSTEM_CONFIG: Dict[str, Any] = {
    "preset_name": "Cau Hinh Chuan Lam Sang (Tran 30mm va Ma 15mm)",
    "step": 3,
    "blur_threshold": 30.0,
    "scale_factor": 0.75,
    "max_frames": 50,
    "subdivision_level": 3,
    "colmap_features": 3500,
    "texture_size": 2048,
    "enable_preflight": True,
    "min_kp_gate": 30,
    "forehead_size_mm": 30.0,
    "cheek_size_mm": 15.0,
    "chin_size_mm": 15.0,
    "fallback_marker_size_mm": 30.0,
    "enable_colmap": False,
    "apply_icp": True,
    "expression_mode": "balanced",
    "last_updated": None,
}


def get_config_filepath() -> Path:
    """Tra ve duong dan tep JSON cau hinh."""
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    return CONFIG_FILE


def load_user_config() -> Dict[str, Any]:
    """
    Nap cau hinh tuy chinh cua nguoi dung tu tep JSON.
    Neu chua co tep hoac tep loi, tra ve cau hinh mac dinh an toan.
    """
    cfg_path = get_config_filepath()
    if not cfg_path.exists():
        return dict(DEFAULT_SYSTEM_CONFIG)

    try:
        with open(cfg_path, "r", encoding="utf-8") as f:
            saved_data = json.load(f)

        merged_config = dict(DEFAULT_SYSTEM_CONFIG)
        if isinstance(saved_data, dict):
            for k, v in saved_data.items():
                if k in merged_config:
                    expected_type = type(DEFAULT_SYSTEM_CONFIG[k])
                    if expected_type in [int, float] and type(v) in [int, float]:
                        merged_config[k] = expected_type(v)
                    elif expected_type == bool and isinstance(v, bool):
                        merged_config[k] = v
                    elif expected_type == str:
                        merged_config[k] = str(v)
                    else:
                        merged_config[k] = v
                else:
                    merged_config[k] = v

        return merged_config
    except Exception as err:
        print(f"Loi khi doc file cau hinh {cfg_path}: {err}")
        return dict(DEFAULT_SYSTEM_CONFIG)


def save_user_config(config_dict: Dict[str, Any], preset_name: Optional[str] = None) -> Tuple[bool, str]:
    """
    Luu cau hinh tuy chinh vao tep JSON tren o cung.
    """
    cfg_path = get_config_filepath()
    try:
        current_cfg = load_user_config()

        for k, v in config_dict.items():
            clean_key = k[4:] if k.startswith("cfg_") else k
            current_cfg[clean_key] = v

        if preset_name:
            current_cfg["preset_name"] = str(preset_name).strip()

        current_cfg["last_updated"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        with open(cfg_path, "w", encoding="utf-8") as f:
            json.dump(current_cfg, f, indent=4, ensure_ascii=False)

        return True, f"Da luu cau hinh '{current_cfg['preset_name']}' luc {current_cfg['last_updated']}!"
    except Exception as err:
        return False, f"Khong the luu cau hinh: {err}"


def reset_user_config() -> Tuple[bool, str]:
    """
    Khoi phuc cau hinh ve tieu chuan mac dinh ban dau.
    """
    cfg_path = get_config_filepath()
    try:
        default_cfg = dict(DEFAULT_SYSTEM_CONFIG)
        default_cfg["last_updated"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with open(cfg_path, "w", encoding="utf-8") as f:
            json.dump(default_cfg, f, indent=4, ensure_ascii=False)
        return True, "Da khoi phuc toan bo tham so ve mac dinh xuat xuong!"
    except Exception as err:
        return False, f"Loi khoi phuc cau hinh: {err}"


def export_config_json_str(config_dict: Optional[Dict[str, Any]] = None) -> str:
    """Xuat cau hinh ra chuoi JSON de nguoi dung tai ve may."""
    if config_dict is None:
        config_dict = load_user_config()
    return json.dumps(config_dict, indent=4, ensure_ascii=False)


def import_config_json_str(json_content: str) -> Tuple[bool, str, Dict[str, Any]]:
    """Nhap va xac thuc cau hinh tu chuoi JSON do nguoi dung tai len."""
    try:
        data = json.loads(json_content)
        if not isinstance(data, dict):
            return False, "Du lieu JSON khong dung cau truc tu dien.", {}

        save_success, msg = save_user_config(data)
        if save_success:
            return True, "Nhap cau hinh thanh cong va da luu tru!", load_user_config()
        else:
            return False, msg, {}
    except json.JSONDecodeError as jde:
        return False, f"Cu phap JSON khong hop le: {jde}", {}
    except Exception as e:
        return False, f"Loi khi nap file: {e}", {}

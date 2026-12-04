# DAST — SDX1 UAV Avionics, Edge AI & Telemetry

> **Democritus Aerospace Team (DAST) | Fixed-Wing Autonomous UAV ("SDX1")**  
> *3rd Place — "The Future of Cities and Smart Sustainable Solutions" (DUTH, Jun 2025)*

## Overview
This repository contains the **onboard Edge AI, camera/Ethernet pipeline, avionics integration, and 4G/LTE telemetry software** developed for the **SDX1** Smart Cities UAV (Fire Detection, Search & Rescue, Environmental Monitoring).

## Key Components
* **Edge AI on NVIDIA Jetson Nano (`jetson_edge_ai/`):**
  * `yolo_live.py`: Real-time GPU-accelerated (`device=0`) YOLOv8 fire & smoke detection with 4-tier hazard classification (`FIRE_AND_SMOKE`, `FIRE_ONLY`, `HIGH_RISK_SMOKE`, `LOW_RISK_SMOKE`) and cooldown event logging.
  * `ai_models.py`, `TestingONNXTransfPipe.py`: Multi-model inference & ONNX/TensorRT testing utilities.
* **Jetson ↔ Raspberry Pi Ethernet & Camera (`docs/jetson_pi_ethernet_link.md`):**
  * Static point-to-point Ethernet link (`192.168.200.1/24` ↔ `192.168.200.2/24` via `nmcli`), hardware-accelerated GStreamer (`nvarguscamerasrc` / `nvv4l2h264enc`) & `libcamera-vid` over `netcat`, and Python 3.8 / PyTorch / TensorRT environment notes for JetPack.
* **Telemetry & Communications (`telemetry_api/`):**
  * `api.py`, `gps.py`: Flask telemetry backend, GPS tracking, and 4G/LTE link architecture (Waveshare SIM7600E-H + Raspberry Pi + F405-WING / ArduPlane flight controller).

*(Note: Airframe CAD and manufacturing files are kept private.)*

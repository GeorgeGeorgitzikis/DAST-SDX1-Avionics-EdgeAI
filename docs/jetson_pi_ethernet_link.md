# Jetson Nano ↔ Raspberry Pi Ethernet Link & Camera Pipeline

## 1. Direct Ethernet Link (`nmcli`)
Dedicated static point-to-point Ethernet link between the **NVIDIA Jetson Nano** (Edge AI) and **Raspberry Pi** (Telemetry / 4G LTE Link):

* **Jetson Nano (`192.168.200.1/24`):**
  ```bash
  sudo nmcli con add type ethernet con-name "UAV_Link" ifname eth0 ip4 192.168.200.1/24
  sudo nmcli con up "UAV_Link"
  ```
* **Raspberry Pi (`192.168.200.2/24`):**
  ```bash
  sudo nmcli con add type ethernet con-name "UAV_Link" ifname eth0 ip4 192.168.200.2/24
  sudo nmcli con up "UAV_Link"
  ```

## 2. Hardware-Accelerated Camera & Streaming
* **Jetson Nano (`nvarguscamerasrc` + `nvv4l2h264enc`):**
  ```bash
  gst-launch-1.0 nvarguscamerasrc sensor-id=0 ! 'video/x-raw(memory:NVMM),width=4608,height=2592,framerate=14/1' ! nvvidconv ! 'video/x-raw(memory:NVMM),width=1920,height=1080' ! nvv4l2h264enc ! h264parse ! matroskamux ! filesink location=live_stream.mkv
  ```
* **Raspberry Pi (`libcamera-vid`):**
  ```bash
  libcamera-vid -t 0 --width 1920 --height 1080 --framerate 10 --bitrate 6000000 --denoise cdn_off -o - | nc <JETSON_IP> <PORT>
  ```

## 3. Jetson Nano YOLOv8 Environment Notes
* Built **Python 3.8.12** from source (`--system-site-packages` venv) on JetPack (Ubuntu 18.04) to resolve PyTorch `1.11.0` / TorchVision `0.12.0` / `onnxruntime-gpu` compatibility for `ultralytics` YOLOv8 and TensorRT inference.

import os
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0" #This disables oneDNN otherwise terminal sends messages about disabling oneDNN.
HF_HUB_OFFLINE=1  #So that it doesn't attempt to download from the HUB
HF_DATASETS_OFFLINE=1 #So that it only uses local datasets

import requests
from PIL import Image
from transformers import AutoFeatureExtractor, pipeline, AutoImageProcessor
from optimum.onnxruntime import ORTModelForImageClassification
#from ONNXModelPipeline2 import ONNXPipeline

preprocessor = AutoImageProcessor.from_pretrained("D:/Giannis/DUTH/UAV/AI/ModelConvert/EdBianchi_fire_detection_PT2ONNX", local_files_only=True)
model = ORTModelForImageClassification.from_pretrained("D:/Giannis/DUTH/UAV/AI/ModelConvert/EdBianchi_fire_detection_PT2ONNX", local_files_only=True)

onnx_image_classifier = pipeline("image-classification", model=model, feature_extractor=preprocessor)


url = "https://plus.unsplash.com/premium_photo-1664303804407-d9c008c38ca1?w=500&auto=format&fit=crop&q=60&ixlib=rb-4.0.3&ixid=M3wxMjA3fDB8MHxzZWFyY2h8MXx8Zm9yZXN0JTIwZmlyZXxlbnwwfHwwfHx8MA%3D%3D"
pred = onnx_image_classifier(url)
print(pred)
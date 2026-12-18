import copy
import time

import cv2
import tritonclient.grpc as grpcclient
import numpy as np
# import torch
from api.infer.Triton_model.yolov11cls.utils.processing import *
from api.infer.Utils.boundingbox import BoundingBox
from tools.logger_tools import CangQiong_Smart_Model_logger as logger

def softmax(f):
    # 坏的实现: 数值问题
    return np.exp(f) / np.sum(np.exp(f))


def yolov11cls(triton_client, service_name, init_data, img, label_to_detect, box_info, conf_thres=-1, iou_thres=-1):
    pretreatment_start = time.time()  # 时间测试
    time_json = {
        "filename": "",
        "model": "",
        "Pretreatment": -1,
        "post_time": -1,
        "processing_time": -1,
        "showtime": -1
    }
    time_json["model"] = service_name

    model_version = ""
    conf_thres = 0.5
    iou_thres = 0.5
    INPUT_DATA = []
    OUTPUT_DATA = []
    label_names = []
    input_shape = []
    if not bool(init_data):
        print("模型信息没有读到")
    else:
        for key, value in init_data.items():
            if key == service_name:
                INPUT_DATA = value["input"]
                OUTPUT_DATA = value["output"]
                if iou_thres == -1:
                    iou_thres = iou_thres
                else:
                    iou_thres = value["iou_thres"]
                if conf_thres == -1:
                    conf_thres = conf_thres
                else:
                    conf_thres = value["conf_thres"]
                model_version = value["model_version"]
                label_names = value["label_names"]
                for input in INPUT_DATA:
                    input_shape.append(input["dims"][-2])
                    input_shape.append(input["dims"][-1])
    inputs = []
    outputs = []
    output_data \
        = []

    input_image_type = {"TYPE_UINT8": np.uint8, "TYPE_FP32": np.float32}

    for input in INPUT_DATA:
        type_data = input["data_type"].split("_")
        inputs.append(grpcclient.InferInput(input["name"], input["dims"], type_data[-1]))
    for OutputName in OUTPUT_DATA:
        outputs.append(grpcclient.InferRequestedOutput(OutputName["name"]))

    input_image_buffer = preprocess(img, input_shape)
    # print(input_image_buffer.shape)
    input_image_buffer = np.expand_dims(input_image_buffer, axis=0)
    input_image = input_image_buffer.astype(input_image_type["TYPE_FP32"])
    inputs[0].set_data_from_numpy(input_image)

    pretreatment_end = time.time()  # 时间测试
    
    if triton_client.is_model_ready(service_name, model_version):
        results = triton_client.infer(model_name=service_name,
                                      inputs=inputs,
                                      outputs=outputs,
                                      model_version=model_version,
                                      client_timeout=30000)
        for output in OUTPUT_DATA:
            results.as_numpy(output["name"])
        for obj in OUTPUT_DATA:
            output_data.append(results.as_numpy(obj["name"]))
        result_to_return = []
        postprocessing_start = time.time()  # 时间测试
        if len(output_data) == 0:
            postprocessing_end = time.time()  # 时间测试
            time_json["Pretreatment"] = pretreatment_end - pretreatment_start
            time_json["post_time"] = postprocessing_start - pretreatment_end
            time_json["processing_time"] = postprocessing_end - postprocessing_start
            return result_to_return, time_json
        rules = label_to_detect if isinstance(label_to_detect, dict) else {}
        detected_objects = postprocess(output_data[0], img.shape[1], img.shape[0], input_shape, 0,
                                       iou_thres, label_names)
        logger.info(f"**************{detected_objects}*****************")
        for box in detected_objects:
            if label_to_detect and box.classname not in label_to_detect:
                continue
            rule = rules.get(box.classname, {})
            threshold = rule["conf"] if rule.get("_override_model_conf") else conf_thres
            if box.confidence > threshold:
                result_to_return.append(box)
        postprocessing_end = time.time()  # 时间测试
        time_json["Pretreatment"] = pretreatment_end - pretreatment_start
        time_json["post_time"] = postprocessing_start - pretreatment_end
        time_json["processing_time"] = postprocessing_end - postprocessing_start
        return result_to_return, time_json


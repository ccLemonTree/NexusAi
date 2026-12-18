import time

import cv2
import tritonclient.grpc as grpcclient
from api.infer.Triton_model.yolov5.utils.processing import *


def yolov5(triton_client, service_name, init_data, img, label_rules,box_info, conf_thres=-1, iou_thres=-1,conf=None):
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
    output_data = []

    for input in INPUT_DATA:
        type_data = input["data_type"].split("_")
        inputs.append(grpcclient.InferInput(input["name"], input["dims"], type_data[-1]))
    for OutputName in OUTPUT_DATA:
        outputs.append(grpcclient.InferRequestedOutput(OutputName["name"]))
    input_image_buffer = preprocess(img, input_shape)
    input_image_buffer = np.expand_dims(input_image_buffer, axis=0)
    input_image = input_image_buffer.astype(np.float32)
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

    result_to_return =[]
    postprocessing_start = time.time()  # 时间测试
    if len(output_data)==0:
        postprocessing_end = time.time()  # 时间测试
        time_json["Pretreatment"] = pretreatment_end - pretreatment_start
        time_json["post_time"] = postprocessing_start - pretreatment_end
        time_json["processing_time"] = postprocessing_end - postprocessing_start
        return result_to_return, time_json

    # NMS 前保留低阈值标签的候选框，之后仍按各自阈值过滤。
    min_conf = min((rule["conf"] for rule in label_rules.values() if rule.get("_override_model_conf")),
                   default=conf_thres)
    min_conf = min(min_conf, conf_thres)
    detected_objects = postprocess(output_data[0], img.shape[1], img.shape[0], input_shape, min_conf,
                                          iou_thres, label_names)
    for box in detected_objects:
        rule = label_rules.get(box.classname)
        if not rule or (not rule.get("_override_model_conf") and box.confidence < conf_thres):
            continue
        if box.confidence > rule["conf"]:
            result_to_return.append(box)

    postprocessing_end = time.time()  # 时间测试
    time_json["Pretreatment"] = pretreatment_end - pretreatment_start
    time_json["post_time"] = postprocessing_start - pretreatment_end
    time_json["processing_time"] = postprocessing_end - postprocessing_start
    return result_to_return, time_json



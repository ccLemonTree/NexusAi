# -*- coding: utf-8 -*-
"""
@File    : processing.py
@Time    : 2026/9/7 11:25
@Author  : 陈冲
@Description : 该文件的功能描述
@Version : 1.0
"""
"""RF-DETR TensorRT 预处理和后处理。"""
import cv2
import numpy as np

from api.infer.Utils.boundingbox import BoundingBox

def preprocess(img, input_shape):
    """将 OpenCV BGR 图像转换为 RF-DETR 的 NCHW 输入。"""
    height, width = input_shape
    image = cv2.resize(img, (width, height), interpolation=cv2.INTER_LINEAR)
    image = image[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 255.0
    image = (image - np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]) / np.array(
        [0.229, 0.224, 0.225], dtype=np.float32
    )[:, None, None]
    return np.ascontiguousarray(image[None])


def postprocess(dets, labels, origin_w, origin_h, label_names):
    """将 RF-DETR 检测框还原到原图坐标并裁剪到图像边界。"""
    boxes_cwh = dets[0]
    # label_names只包含业务类别，顺序必须与训练标签编号一致。
    num_classes = len(label_names)
    if num_classes == 0 or labels.shape[-1] < num_classes + 1:
        raise ValueError(
            f"模型类别输出维度为{labels.shape[-1]}，"
            f"与业务类别数量{num_classes}不匹配"
        )
    logits = labels[0, :, :len(label_names)]
    scores_all = 1.0 / (1.0 + np.exp(-np.clip(logits, -88, 88)))
    class_ids = scores_all.argmax(axis=1)
    scores = scores_all.max(axis=1)

    results = []
    for box, class_id, score in zip(boxes_cwh, class_ids, scores):
        cx, cy, width, height = box
        x1 = max(0.0, float((cx - width / 2) * origin_w))
        y1 = max(0.0, float((cy - height / 2) * origin_h))
        x2 = min(origin_w, float((cx + width / 2) * origin_w))
        y2 = min(origin_h, float((cy + height / 2) * origin_h))
        if x2 <= x1 or y2 <= y1:
            continue
        class_id = int(class_id)
        label_name = label_names[class_id] if class_id < len(label_names) else f"ID_{class_id}"
        results.append(BoundingBox(class_id, score, x1, x2, y1, y2, origin_w, origin_h, label_name))
    return results


def merge_close_boxes(boxes, max_distance=200):
    """将同标签且边缘距离不超过阈值的框连锁聚合，保留最高置信度。"""
    merged = []
    pending = list(boxes)
    while pending:
        group = [pending.pop(0)]
        # 按原框的邻接关系扩展分组，避免外包矩形吸收不相邻的目标。
        for current in group:
            unmatched = []
            for candidate in pending:
                dx = max(current.x1 - candidate.x2, candidate.x1 - current.x2, 0)
                dy = max(current.y1 - candidate.y2, candidate.y1 - current.y2, 0)
                if current.classname == candidate.classname and dx * dx + dy * dy <= max_distance * max_distance:
                    group.append(candidate)
                else:
                    unmatched.append(candidate)
            pending = unmatched

        if len(group) == 1:
            merged.append(group[0])
            continue
        best = max(group, key=lambda box: box.confidence)
        merged.append(BoundingBox(
            best.classID,
            best.confidence,
            min(box.x1 for box in group),
            max(box.x2 for box in group),
            min(box.y1 for box in group),
            max(box.y2 for box in group),
            best.image_width,
            best.image_height,
            best.classname,
        ))
    return merged

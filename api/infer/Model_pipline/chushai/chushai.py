# -*- coding: utf-8 -*-
"""
@File    : chushai.py
@Time    : 2026/9/18 10:03
@Author  : 陈冲
@Description : 该文件的功能描述
@Version : 1.0
"""
from api.infer.Utils.boundingbox import BoundingBox
from api.infer.Utils.class_info import ModelClass
from tools.logger_tools import CangQiong_Smart_Model_logger as logger

class Model(ModelClass):

    def execute(self):
        try:
            boundingboxs = []
            for info in self.logicResult:
                # 用取整前的坐标计算扩框，避免小目标丢失精度。
                w = info.orix2 - info.orix1
                h = info.oriy2 - info.oriy1
                if w <= 0 or h <= 0:
                    continue
                box_ratio = w * h / (info.image_width * info.image_height)
                scale = max(0.0, 1.0 - box_ratio / 0.3)
                expand_ratio = 0.1 + (1.5 - 0.1) * scale
                dx, dy = w * expand_ratio / 2, h * expand_ratio / 2
                expanded = BoundingBox(
                    info.classID, info.confidence,
                    max(0.0, info.orix1 - dx), min(info.image_width, info.orix2 + dx),
                    max(0.0, info.oriy1 - dy), min(info.image_height, info.oriy2 + dy),
                    info.image_width, info.image_height, self.logicModelName,
                    parames_vector=info.parames_vector, threeDtimes=info.threeDtimes, mask=info.mask,
                )
                expanded.orig_classname = info.orig_classname
                boundingboxs.append(expanded)
            return boundingboxs,[]
        except Exception as e:
            logger.error(f"{self.logicModelName} {e}")
            logger.error(e.__traceback__.tb_frame.f_globals["__file__"])
            logger.error(e.__traceback__.tb_lineno)
            return [], []

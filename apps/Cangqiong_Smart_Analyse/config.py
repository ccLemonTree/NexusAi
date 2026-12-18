import requests
from fastapi import APIRouter
import os
from tools.init import client, chat_infer, cfg
from api.infer.Utils.analyse_utils import LabelToModel
from api.infer.Utils.config import label_conf_fields
import json

router = APIRouter()


def _logic_params(model, names):
    params = []
    for item in model["param"]:
        if "conf" not in item:
            params.append(item)
            continue
        for index in (0, 1):
            if index not in model:
                continue
            stage = model[index]
            for field, label in label_conf_fields(stage, index).items():
                default = stage.get("label_conf", {}).get(label, item["conf"])
                if 1 not in model and len(stage["label"]) == 1:
                    params.append({**item, "conf": default})
                    continue
                prefix = ("第一轮", "第二轮")[index] if 1 in model else ""
                params.append({field: default, "desc": f"{prefix}{names.get(label, label)}置信度"})
    return params


# 模型能力查询 （提供当前支持的所有模型）并提供在线状态，不在线需要
@router.post("/abilityProvided")
async def abilityProvided():
    """


    """

    onlines_label = []

    # 获取Triton加载的模型状态
    online = []
    response = requests.post(f"http://{os.getenv('TRITON_MODEL_STATUS')}/v2/repository/index")
    model_status = response.json()
    for i in model_status:
        status = i.get("state", "offline")
        if status == "READY":
            online.append(i['name'])

    # 逻辑标签取决于基础标签所属的模型是否存在，因此先判断基础标签

    logic_config = cfg.logicModelDict
    names = {label: zh for model in cfg.unlogicModelDict.values()
             for label, zh in zip(model["classes"], model.get("classes_zh", []))}
    names.update({"sam3_Dog": "狗", "sam3_Person": "人员", "sam3_Leash": "狗绳",
                  "sam3_Phone": "手机", "face_vector": "人脸匹配"})
    for key, value in logic_config.items():
        belongmodel = set()
        flag = True
        for skey, svalue in logic_config[key].items():
            if isinstance(svalue, dict):
                data = svalue.get('label', None)
                if data is not None:
                    for d in data:
                        isdata,_ = LabelToModel([d], cfg.unlogicModelDict)
                        if len(isdata) == 0:
                            flag = False
                            break
                        else:
                            belongmodel.add(*isdata.keys())

        if logic_config[key]['show']:
            onlines_label.append({
                key: {"status": "online" if flag else "offline",
                      "params": _logic_params(value, names),
                      "type": "logic",
                      "belong_model": list(belongmodel),
                      "desc": logic_config[key]['label_desc']
                      }
            })
    for small_modle in os.listdir("api/infer/Triton_model/weights"):
        status = "offline"
        if small_modle in online:
            status = "online"
        with open(os.path.join("api/infer/Triton_model/weights", small_modle, "config.json"),encoding='utf-8') as f:
            data = json.load(f)
            if str(data.get('show', True)).lower() == "false" or data.get('show') is False:
                continue
            labels = data['classes']
            labels_zh = data['classes_zh']
            for index, name in enumerate(labels):
                try:
                    onlines_label.append(
                        {
                            name: {
                                "status": status,
                                "params": [{
                                        "conf": data["conf_thres"],
                                        "desc": "置信度"
                                    },
                                    {
                                        "iou": data["iou_thres"],
                                        "desc": "重叠度"
                                    }
                                ],
                                "belong_model": [small_modle],
                                "desc": labels_zh[index],
                                "type": "unlogic"
                            }
                        }
                    )
                except Exception:
                    pass

    return onlines_label

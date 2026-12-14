import requests
import base64
import os
import json
import sys
url = "http://127.0.0.1:8000/ai/seefor/api/analyse/utils/vllm/frame"

# 目标图片文件夹
img_dir = sys.argv[1] #r"D1775184439375"
label_file = os.path.join(img_dir, "label.txt")

# 读取label文件，获取bbox信息
bbox_list = []
if os.path.exists(label_file):
    with open(label_file, "r") as f:
        for line in f.readlines():
            line = line.strip()
            if not line:
                continue
            parts = line.split(",")
            if len(parts) >= 5:
                fname, x1, y1, x2, y2 = parts[0], int(parts[1]), int(parts[2]), int(parts[3]), int(parts[4])
                bbox_list.append({
                    "filename": fname,
                    "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                    "width": x2 - x1, "height": y2 - y1
                })
    print(f"读取到 {len(bbox_list)} 个bbox标注")
    for b in bbox_list:
        print(f"  文件: {b['filename']}, bbox: ({b['x1']},{b['y1']})-({b['x2']},{b['y2']}), w={b['width']}, h={b['height']}")

# 遍历目录下所有图片，按文件名排序
image_exts = (".jpg", ".jpeg", ".png")
img_files = sorted([f for f in os.listdir(img_dir) if f.lower().endswith(image_exts)])
print(f"\n发现 {len(img_files)} 张图片: {img_files}")

# 构建 image_list（第一张带 bbox，后续不带）
image_list = []
for idx, fname in enumerate(img_files):
    b64_str = os.path.join(img_dir, fname)
    #with open(img_path, "rb") as f:
    #    b64_str = base64.b64encode(f.read()).decode("utf-8")

    item = {
        "data_type": "localfile",
        "data_value": b64_str,
        "image_bbox": []
    }

    # 第一张图片带 bbox 信息
    if idx == 0 and bbox_list:
        item["image_bbox"] = [{
            "label": "火情检测",
            "confidence": 0.9,
            "ltx": bbox_list[0]["x1"],
            "lty": bbox_list[0]["y1"],
            "width": bbox_list[0]["width"],
            "height": bbox_list[0]["height"],
            "otherInfo": {
                "ocr_list": {
                    "进入": "129",
                    "离开": "130"
                }
            },
            "ImageWidth": 1024,
            "ImageHeight": 768
        }]
        print(f"  第{idx}张图片 ({fname}) 带bbox: ltx={bbox_list[0]['x1']}, lty={bbox_list[0]['y1']}, w={bbox_list[0]['width']}, h={bbox_list[0]['height']}")

    image_list.append(item)

payload = {
    "prompt": "请分析图片中是否存在火情或烟雾风险",
    "question": "图中是否存在火情？",
    "image_list": image_list
}
print(payload)
# 打印请求概要（避免刷屏）
print(f"\n请求概览:")
print(f"  prompt: {payload['prompt']}")
print(f"  question: {payload['question']}")
print(f"  image_list 长度: {len(payload['image_list'])}")
for i, item in enumerate(payload['image_list']):
    bbox_count = len(item['image_bbox'])
    b64_len = len(item['data_value'])
    print(f"    [{i}] data_type={item['data_type']}, base64长度={b64_len}, bbox数量={bbox_count}")

# 发送请求
print(f"\n正在发送请求到 {url} ...")
try:
    resp = requests.post(url, json=payload, timeout=120)
    print(f"\nstatus_code: {resp.status_code}")
    print(f"response text: {resp.text[:2000]}")
    if resp.status_code == 200:
        print(f"\nparsed response:")
        print(json.dumps(resp.json(), indent=2, ensure_ascii=False))
    else:
        print(f"\nheaders: {dict(resp.headers)}")
except requests.exceptions.Timeout:
    print("请求超时 (120s)")
except requests.exceptions.ConnectionError as e:
    print(f"连接失败: {e}")
except Exception as e:
    print(f"请求异常: {e}")
    import traceback
    traceback.print_exc()

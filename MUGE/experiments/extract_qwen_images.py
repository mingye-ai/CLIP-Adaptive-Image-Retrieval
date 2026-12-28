
# -*- coding: utf-8 -*-
"""
从 MUGE 验证集 LMDB 提取自适应候选图片
先提取前5条查询，用于检查图片读取和 API 测试
"""

import os
import json
import base64
import lmdb

from PIL import Image
from io import BytesIO


ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)

# MUGE 验证集图片数据库
LMDB_PATH = os.path.join(
    ROOT, "MUGE", "MUGE", "lmdb", "valid", "imgs"
)

# 自适应候选清单
PREDICTION_PATH = os.path.join(
    ROOT, "MUGE", "experiments", "zero_shot_valid",
    "valid_predictions_adaptive.jsonl"
)

# 图片输出目录
OUTPUT_DIR = os.path.join(
    ROOT, "MUGE", "experiments", "qwen_test_images"
)

# 先提取前5条查询
MAX_QUERIES = 5


def load_predictions():
    records = []

    with open(PREDICTION_PATH, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= MAX_QUERIES:
                break

            if line.strip():
                records.append(json.loads(line))

    return records


def main():
    print("=" * 55)
    print("MUGE 自适应候选图片提取")
    print("=" * 55)

    if not os.path.exists(LMDB_PATH):
        raise FileNotFoundError("找不到 LMDB：" + LMDB_PATH)

    records = load_predictions()

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    env = lmdb.open(
        LMDB_PATH,
        readonly=True,
        create=False,
        lock=False,
        readahead=False,
        meminit=False
    )

    success = 0
    failed = []

    try:
        with env.begin(write=False) as txn:
            for record in records:
                text_id = record["text_id"]

                for rank, image_id in enumerate(
                    record["image_ids"], start=1
                ):
                    key = str(image_id).encode("utf-8")
                    image_data = txn.get(key)

                    if image_data is None:
                        print("图片不存在：", image_id)
                        failed.append(image_id)
                        continue

                    try:
                        image_bytes = base64.urlsafe_b64decode(
                            image_data
                        )

                        image = Image.open(
                            BytesIO(image_bytes)
                        ).convert("RGB")

                        filename = (
                            "text_{}_rank_{}_image_{}.jpg".format(
                                text_id, rank, image_id
                            )
                        )

                        save_path = os.path.join(
                            OUTPUT_DIR, filename
                        )

                        image.save(save_path, "JPEG", quality=90)

                        success += 1

                        print(
                            "提取成功：查询 {}，排名 {}，图片 {}".format(
                                text_id, rank, image_id
                            )
                        )

                    except Exception as e:
                        print("图片解码失败：", image_id, repr(e))
                        failed.append(image_id)

    finally:
        env.close()

    print("\n" + "=" * 55)
    print("图片提取完成！")
    print("查询数量：", len(records))
    print("成功提取：", success)
    print("失败数量：", len(failed))
    print("图片保存目录：", OUTPUT_DIR)
    print("=" * 55)


if __name__ == "__main__":
    main()

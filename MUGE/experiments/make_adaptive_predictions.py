
# -*- coding: utf-8 -*-
"""
生成 MUGE 自适应候选图片清单
初始阈值：0.003
不修改固定 Top-5 实验文件
"""

import os
import json
import csv
import numpy as np


ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)

DATA_DIR = os.path.join(
    ROOT, "MUGE", "experiments", "zero_shot_valid"
)

INPUT_PATH = os.path.join(
    DATA_DIR, "valid_top5_similarity.jsonl"
)

OUTPUT_PATH = os.path.join(
    DATA_DIR, "valid_predictions_adaptive.jsonl"
)

THRESHOLD = 0.003


def load_jsonl(path):
    data = []

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line))

    return data


def choose_candidate_count(scores, threshold):
    scores = np.asarray(scores, dtype=np.float32)
    gaps = scores[:-1] - scores[1:]

    for i, gap in enumerate(gaps):
        if gap >= threshold:
            return i + 1

    return len(scores)


def main():
    print("=" * 55)
    print("MUGE 自适应候选生成")
    print("=" * 55)

    print("相似度阈值：", THRESHOLD)

    records = load_jsonl(INPUT_PATH)

    total_images = 0
    count_distribution = {i: 0 for i in range(1, 6)}

    os.makedirs(DATA_DIR, exist_ok=True)

    with open(OUTPUT_PATH, "w", encoding="utf-8") as fout:
        for item in records:
            scores = item["scores"]
            image_ids = item["image_ids"]

            k = choose_candidate_count(scores, THRESHOLD)

            selected_ids = image_ids[:k]
            selected_scores = scores[:k]

            result = {
                "text_id": item["text_id"],
                "image_ids": selected_ids,
                "scores": selected_scores,
                "candidate_count": k
            }

            fout.write(
                json.dumps(result, ensure_ascii=False) + "\n"
            )

            total_images += k
            count_distribution[k] += 1

    total_queries = len(records)
    average_images = total_images / total_queries

    print("\n自适应候选生成完成！")
    print("查询数量：", total_queries)
    print("候选图片总数：", total_images)
    print("平均候选图片数：{:.3f}".format(average_images))

    print("\n候选数量分布：")
    for k, count in count_distribution.items():
        print("{} 张图片：{} 条查询".format(k, count))

    print("\n结果保存位置：")
    print(OUTPUT_PATH)


if __name__ == "__main__":
    main()


# -*- coding: utf-8 -*-
"""
MUGE 自适应候选数量实验
根据 Top-5 相邻相似度差距动态选择候选数量
"""

import os
import json
import csv
import numpy as np


ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)

SIMILARITY_PATH = os.path.join(
    ROOT, "MUGE", "experiments", "zero_shot_valid",
    "valid_top5_similarity.jsonl"
)

GROUND_TRUTH_PATH = os.path.join(
    ROOT, "MUGE", "valid_texts.jsonl"
)

OUTPUT_PATH = os.path.join(
    ROOT, "MUGE", "experiments", "zero_shot_valid",
    "adaptive_threshold_results.csv"
)


def load_jsonl(path):
    data = []

    if not os.path.exists(path):
        raise FileNotFoundError("找不到文件：" + path)

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line))

    return data


def choose_candidate_count(scores, threshold):
    """
    找到第一个达到阈值的相邻分差。
    如果第i张和第i+1张之间出现明显分差，
    就保留前i张。
    """
    scores = np.asarray(scores, dtype=np.float32)

    gaps = scores[:-1] - scores[1:]

    for i, gap in enumerate(gaps):
        if gap >= threshold:
            return i + 1

    return 5


def main():
    print("=" * 55)
    print("MUGE 自适应候选数量阈值实验")
    print("=" * 55)

    predictions = load_jsonl(SIMILARITY_PATH)
    ground_truth = load_jsonl(GROUND_TRUTH_PATH)

    gt_dict = {
        str(item["text_id"]): set(
            str(x) for x in item["image_ids"]
        )
        for item in ground_truth
    }

    print("相似度记录数量：", len(predictions))
    print("真实标注数量：", len(ground_truth))

    # 测试不同的分差阈值
    thresholds = [
        0.003,
        0.004,
        0.005,
        0.006,
        0.008,
        0.010,
        0.012,
        0.015,
        0.020
    ]

    results = []

    print("\n开始测试不同阈值...\n")

    for threshold in thresholds:
        total = 0
        correct = 0
        total_images = 0

        count_distribution = {
            1: 0,
            2: 0,
            3: 0,
            4: 0,
            5: 0
        }

        for item in predictions:
            text_id = str(item["text_id"])

            if text_id not in gt_dict:
                continue

            image_ids = item["image_ids"]
            scores = item["scores"]

            k = choose_candidate_count(
                scores, threshold
            )

            selected_ids = set(
                str(x) for x in image_ids[:k]
            )

            true_ids = gt_dict[text_id]

            total += 1
            total_images += k
            count_distribution[k] += 1

            if selected_ids & true_ids:
                correct += 1

        accuracy = (
            correct / total * 100 if total else 0
        )

        average_images = (
            total_images / total if total else 0
        )

        result = {
            "threshold": threshold,
            "total": total,
            "correct": correct,
            "accuracy": accuracy,
            "average_images": average_images,
            "count_1": count_distribution[1],
            "count_2": count_distribution[2],
            "count_3": count_distribution[3],
            "count_4": count_distribution[4],
            "count_5": count_distribution[5]
        }

        results.append(result)

        print(
            "阈值：{:.3f} | 准确率：{:.2f}% | "
            "平均图片数：{:.3f} | 正确查询：{}".format(
                threshold,
                accuracy,
                average_images,
                correct
            )
        )

    # 保存实验数据
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)

    with open(
        OUTPUT_PATH, "w", newline="", encoding="utf-8-sig"
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=list(results[0].keys())
        )
        writer.writeheader()
        writer.writerows(results)

    print("\n" + "=" * 55)
    print("实验完成！")
    print("结果保存：", OUTPUT_PATH)
    print("=" * 55)


if __name__ == "__main__":
    main()

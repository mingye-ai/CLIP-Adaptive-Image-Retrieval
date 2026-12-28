
# -*- coding: utf-8 -*-
"""
分析 MUGE 验证集 Top-5 图文相似度分布
不修改原有特征文件和固定 Top-5 结果
"""

import os
import json
import numpy as np
from tqdm import tqdm

ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)

IMAGE_FEATURE_PATH = os.path.join(
    ROOT, "MUGE", "experiments", "zero_shot_valid",
    "valid_imgs.img_feat.jsonl"
)

TEXT_FEATURE_PATH = os.path.join(
    ROOT, "MUGE", "experiments", "zero_shot_valid",
    "valid_texts.txt_feat.jsonl"
)

OUTPUT_PATH = os.path.join(
    ROOT, "MUGE", "experiments", "zero_shot_valid",
    "valid_top5_similarity.jsonl"
)


def load_features(path, id_key):
    ids = []
    features = []

    print("\n正在读取：", path)

    with open(path, "r", encoding="utf-8") as f:
        for line in tqdm(f):
            item = json.loads(line)
            ids.append(item[id_key])
            features.append(item["feature"])

    features = np.asarray(features, dtype=np.float32)

    norms = np.linalg.norm(features, axis=1, keepdims=True)
    features /= np.maximum(norms, 1e-12)

    print("读取数量：", len(ids))
    return ids, features


def main():
    image_ids, image_features = load_features(
        IMAGE_FEATURE_PATH, "image_id"
    )

    text_ids, text_features = load_features(
        TEXT_FEATURE_PATH, "text_id"
    )

    print("\n开始计算 Top-5 相似度...")

    all_scores = []

    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)

    with open(OUTPUT_PATH, "w", encoding="utf-8") as fout:
        for text_id, text_feature in tqdm(
            zip(text_ids, text_features),
            total=len(text_ids)
        ):
            scores = image_features @ text_feature

            indices = np.argsort(scores)[::-1][:5]

            top_ids = [image_ids[i] for i in indices]
            top_scores = [float(scores[i]) for i in indices]

            all_scores.append(top_scores)

            result = {
                "text_id": text_id,
                "image_ids": top_ids,
                "scores": top_scores
            }

            fout.write(
                json.dumps(result, ensure_ascii=False) + "\n"
            )

    all_scores = np.asarray(all_scores)

    print("\n" + "=" * 55)
    print("MUGE Top-5 相似度分析完成")
    print("=" * 55)

    print("查询数量：", len(all_scores))

    for i in range(5):
        print(
            "Top-{} 平均相似度：{:.4f}".format(
                i + 1, np.mean(all_scores[:, i])
            )
        )

    gaps = all_scores[:, :-1] - all_scores[:, 1:]

    print("\n相邻排名平均分差：")
    for i in range(4):
        print(
            "第{}名与第{}名：{:.4f}".format(
                i + 1, i + 2, np.mean(gaps[:, i])
            )
        )

    print("\n第一条查询的结果：")
    print(json.dumps({
        "text_id": text_ids[0],
        "image_ids": [
            image_ids[i]
            for i in np.argsort(
                image_features @ text_features[0]
            )[::-1][:5]
        ],
        "scores": all_scores[0].tolist()
    }, ensure_ascii=False, indent=2))

    print("\n结果保存位置：", OUTPUT_PATH)


if __name__ == "__main__":
    main()

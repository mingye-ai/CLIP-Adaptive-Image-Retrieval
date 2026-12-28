
# -*- coding: utf-8 -*-
"""
MUGE CPU版 Top-K 图文检索程序
兼容 Chinese-CLIP 官方特征 JSONL 格式
"""

import os
import json
import argparse
import numpy as np
from tqdm import tqdm


def load_features(path, id_key):
    """读取官方格式的特征文件"""

    ids = []
    features = []

    print(f"\n正在读取：{path}")

    with open(path, "r", encoding="utf-8") as fin:
        for line in tqdm(fin):
            obj = json.loads(line)

            ids.append(obj[id_key])
            features.append(obj["feature"])

    features = np.asarray(features, dtype=np.float32)

    if len(features) == 0:
        raise ValueError(f"特征文件为空：{path}")

    if not np.isfinite(features).all():
        raise ValueError(f"特征中存在非有限数值：{path}")

    # 再次归一化，确保内积等价于余弦相似度
    norms = np.linalg.norm(features, axis=1, keepdims=True)
    features = features / np.maximum(norms, 1e-12)

    print("读取数量：", len(ids))
    print("特征维度：", features.shape[1])

    return ids, features


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--top-k", type=int, default=5)

    parser.add_argument(
        "--image-feats",
        default=(
            r"MUGE\experiments\zero_shot_valid"
            r"\valid_imgs.img_feat.jsonl"
        )
    )

    parser.add_argument(
        "--text-feats",
        default=(
            r"MUGE\experiments\zero_shot_valid"
            r"\valid_texts.txt_feat.jsonl"
        )
    )

    parser.add_argument(
        "--output",
        default=(
            r"MUGE\experiments\zero_shot_valid"
            r"\valid_predictions_top5.jsonl"
        )
    )

    args = parser.parse_args()

    if args.top_k <= 0:
        raise ValueError("top-k 必须大于 0")

    # 读取图片特征
    image_ids, image_features = load_features(
        args.image_feats, "image_id"
    )

    # 读取文本特征
    text_ids, text_features = load_features(
        args.text_feats, "text_id"
    )

    if image_features.shape[1] != text_features.shape[1]:
        raise ValueError("图片和文本特征维度不一致")

    k = min(args.top_k, len(image_ids))

    print("\n开始计算图文相似度...")
    print("图片数量：", len(image_ids))
    print("文本数量：", len(text_ids))
    print("Top-K：", k)

    os.makedirs(
        os.path.dirname(os.path.abspath(args.output)),
        exist_ok=True
    )

    with open(args.output, "w", encoding="utf-8") as fout:

        for text_id, text_feature in tqdm(
            zip(text_ids, text_features),
            total=len(text_ids)
        ):
            # 归一化特征内积 = 余弦相似度
            scores = image_features @ text_feature

            # 取得相似度最高的K张图片
            indices = np.argsort(scores)[::-1][:k]

            predictions = [
                image_ids[i] for i in indices
            ]

            result = {
                "text_id": text_id,
                "image_ids": predictions
            }

            fout.write(
                json.dumps(result, ensure_ascii=False) + "\n"
            )

    print("\n" + "=" * 50)
    print("Top-K 检索完成！")
    print("图片数量：", len(image_ids))
    print("文本数量：", len(text_ids))
    print("Top-K：", k)
    print("结果文件：", os.path.abspath(args.output))
    print("=" * 50)

    # 显示第一条检索结果
    with open(args.output, "r", encoding="utf-8") as fin:
        first = json.loads(fin.readline())

    print("\n第一条检索结果：")
    print(json.dumps(first, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()


# -*- coding: utf-8 -*-
"""
MUGE 完整数据集 CPU 特征提取
官方 Chinese-CLIP ViT-B/16
支持完整提取和小规模测试
"""

import os
import sys
import json
import argparse

import torch
from torch.utils.data import DataLoader, Subset

ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)

sys.path.insert(0, os.path.join(ROOT, "Chinese-CLIP"))

from cn_clip import clip
from cn_clip.eval.data import EvalImgDataset, EvalTxtDataset


MODEL_PATH = os.path.join(
    ROOT, "Chinese-CLIP", "clip_cn_vit-b-16.pt"
)

VISION_MODEL = "ViT-B-16"
TEXT_MODEL = "RoBERTa-wwm-ext-base-chinese"

CONTEXT_LENGTH = 52
IMAGE_RESOLUTION = 224


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--split",
        default="valid",
        choices=["valid", "test"]
    )

    # 0 表示提取全部数据
    parser.add_argument("--max-images", type=int, default=0)
    parser.add_argument("--max-texts", type=int, default=0)

    parser.add_argument("--image-batch-size", type=int, default=4)
    parser.add_argument("--text-batch-size", type=int, default=16)

    parser.add_argument("--threads", type=int, default=4)

    return parser.parse_args()


def write_records(fout, ids, features, id_key):
    """将一批特征直接写入 JSONL 文件"""

    for item_id, feature in zip(ids, features.tolist()):
        record = {
            id_key: int(item_id),
            "feature": feature
        }

        fout.write(
            json.dumps(record, ensure_ascii=False) + "\n"
        )


def main():
    args = parse_args()

    if args.max_images < 0 or args.max_texts < 0:
        raise ValueError("样本数量不能为负数")

    torch.set_num_threads(args.threads)

    device = torch.device("cpu")

    data_root = os.path.join(ROOT, "MUGE", "MUGE")

    image_lmdb = os.path.join(
        data_root, "lmdb", args.split, "imgs"
    )

    text_jsonl = os.path.join(
        data_root, f"{args.split}_texts.jsonl"
    )

    output_dir = os.path.join(
        ROOT, "MUGE", "experiments",
        f"zero_shot_{args.split}"
    )

    os.makedirs(output_dir, exist_ok=True)

    image_output = os.path.join(
        output_dir,
        f"{args.split}_imgs.img_feat.jsonl"
    )

    text_output = os.path.join(
        output_dir,
        f"{args.split}_texts.txt_feat.jsonl"
    )

    print("=" * 55)
    print("MUGE CPU 完整特征提取")
    print("=" * 55)
    print("数据集：", args.split)
    print("运行设备：CPU")
    print("图片批次：", args.image_batch_size)
    print("文本批次：", args.text_batch_size)

    for path in [MODEL_PATH, image_lmdb, text_jsonl]:
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"文件或目录不存在：{path}"
            )

    # 加载模型
    print("\n正在加载 Chinese-CLIP 模型...")

    model, preprocess = clip.load_from_name(
        MODEL_PATH,
        device="cpu",
        vision_model_name=VISION_MODEL,
        text_model_name=TEXT_MODEL,
        input_resolution=IMAGE_RESOLUTION
    )

    model.eval()
    model.to(device)

    print("模型加载成功！")

    # ==================================
    # 一、提取文本特征
    # ==================================

    print("\n===== 开始提取文本特征 =====")

    text_dataset = EvalTxtDataset(
        text_jsonl,
        max_txt_length=CONTEXT_LENGTH
    )

    total_texts = len(text_dataset)

    text_count = (
        min(args.max_texts, total_texts)
        if args.max_texts > 0
        else total_texts
    )

    text_subset = Subset(
        text_dataset,
        range(text_count)
    )

    text_loader = DataLoader(
        text_subset,
        batch_size=args.text_batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
        drop_last=False
    )

    print("文本总数：", total_texts)
    print("本次提取：", text_count)

    text_written = 0

    with open(text_output, "w", encoding="utf-8") as fout:
        model.eval()

        with torch.inference_mode():
            for text_ids, texts in __import__(
                "tqdm"
            ).tqdm(text_loader, desc="文本特征提取"):

                texts = texts.to(device)

                features = model.encode_text(texts)

                features = features / features.norm(
                    dim=-1, keepdim=True
                ).clamp(min=1e-12)

                write_records(
                    fout,
                    text_ids.tolist(),
                    features,
                    "text_id"
                )

                text_written += len(text_ids)

                fout.flush()

    print("文本特征提取完成：", text_written)
    print("保存位置：", text_output)

    # ==================================
    # 二、提取图片特征
    # ==================================

    print("\n===== 开始提取图片特征 =====")

    image_dataset = EvalImgDataset(
        image_lmdb,
        resolution=IMAGE_RESOLUTION
    )

    total_images = len(image_dataset)

    image_count = (
        min(args.max_images, total_images)
        if args.max_images > 0
        else total_images
    )

    image_subset = Subset(
        image_dataset,
        range(image_count)
    )

    image_loader = DataLoader(
        image_subset,
        batch_size=args.image_batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
        drop_last=False
    )

    print("图片总数：", total_images)
    print("本次提取：", image_count)

    image_written = 0

    try:
        with open(image_output, "w", encoding="utf-8") as fout:
            model.eval()

            with torch.inference_mode():
                for image_ids, images in __import__(
                    "tqdm"
                ).tqdm(image_loader, desc="图片特征提取"):

                    images = images.to(device)

                    features = model.encode_image(images)

                    features = features / features.norm(
                        dim=-1, keepdim=True
                    ).clamp(min=1e-12)

                    write_records(
                        fout,
                        image_ids.tolist(),
                        features,
                        "image_id"
                    )

                    image_written += len(image_ids)

                    fout.flush()

    finally:
        image_dataset.txn_imgs.abort()
        image_dataset.env_imgs.close()

    print("图片特征提取完成：", image_written)
    print("保存位置：", image_output)

    # ==================================
    # 三、检查结果
    # ==================================

    print("\n" + "=" * 55)
    print("特征提取任务完成！")
    print("=" * 55)

    print("文本特征数量：", text_written)
    print("图片特征数量：", image_written)
    print("特征维度：512")
    print("运行设备：CPU")

    print("\n文本文件：", text_output)
    print("图片文件：", image_output)

    if args.max_images == 0 and args.max_texts == 0:
        print("\n当前为完整数据集提取模式。")

    print("\n全部完成！")


if __name__ == "__main__":
    main()

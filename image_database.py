
import os
import json
import torch
import numpy as np
from PIL import Image
from tqdm import tqdm
from transformers import ChineseCLIPProcessor, ChineseCLIPModel

MODEL_PATH = (
    r"modelscope_cache\models\AI-ModelScope--chinese-clip-vit-base-patch16"
    r"\snapshots\master"
)

IMAGE_DIRS = {
    "train": "dataset/train",
    "test": "dataset/test"
}

OUTPUT_DIR = "feature_database"

device = "cuda" if torch.cuda.is_available() else "cpu"


def load_model():
    print("正在加载 Chinese-CLIP...")

    processor = ChineseCLIPProcessor.from_pretrained(
        MODEL_PATH,
        local_files_only=True
    )

    model = ChineseCLIPModel.from_pretrained(
        MODEL_PATH,
        local_files_only=True
    )

    model.to(device)
    model.eval()

    print("模型加载成功！")
    return processor, model


def get_images(folder):
    image_list = []

    for root, _, files in os.walk(folder):
        for filename in files:
            if filename.lower().endswith(
                (".jpg", ".jpeg", ".png", ".bmp")
            ):
                path = os.path.join(root, filename)
                label = os.path.basename(root)
                image_list.append((path, label))

    return sorted(image_list)


def extract_features(processor, model, image_list):
    features = []
    valid_paths = []
    valid_labels = []

    for path, label in tqdm(image_list, desc="提取图片特征"):
        try:
            image = Image.open(path).convert("RGB")

            # 只处理图片，不调用文本编码器
            inputs = processor(
                images=image,
                return_tensors="pt"
            )

            pixel_values = inputs["pixel_values"].to(device)

            with torch.no_grad():
                # 第一步：提取视觉特征
                vision_outputs = model.vision_model(
                    pixel_values=pixel_values
                )

                # 第二步：获取视觉编码器的池化输出
                image_features = vision_outputs.pooler_output

                # 第三步：映射到 CLIP 共同特征空间
                image_features = model.visual_projection(
                    image_features
                )

                # 第四步：归一化
                image_features = image_features / image_features.norm(
                    dim=-1,
                    keepdim=True
                ).clamp(min=1e-12)

            features.append(image_features.cpu().numpy()[0])
            valid_paths.append(path)
            valid_labels.append(label)

        except Exception as e:
            print("\n处理失败：", path, repr(e))

    return (
        np.asarray(features, dtype=np.float32),
        valid_paths,
        valid_labels
    )

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    processor, model = load_model()

    for dataset_name, folder in IMAGE_DIRS.items():
        print(f"\n正在处理：{dataset_name}")

        image_list = get_images(folder)
        print("待处理图片数量：", len(image_list))

        features, paths, labels = extract_features(
            processor, model, image_list
        )

        if len(features) != len(image_list):
            print(
                f"警告：成功 {len(features)} 张，"
                f"失败 {len(image_list) - len(features)} 张"
            )

        if len(features) == 0:
            raise RuntimeError(
                f"{dataset_name} 没有成功提取任何图片特征！"
            )

        np.save(
            os.path.join(
                OUTPUT_DIR,
                f"{dataset_name}_features.npy"
            ),
            features
        )

        metadata = {
            "paths": paths,
            "labels": labels
        }

        with open(
            os.path.join(
                OUTPUT_DIR,
                f"{dataset_name}_metadata.json"
            ),
            "w",
            encoding="utf-8"
        ) as f:
            json.dump(
                metadata,
                f,
                ensure_ascii=False,
                indent=4
            )

        print(f"\n{dataset_name} 特征保存成功！")
        print("成功图片数量：", len(paths))
        print("特征矩阵形状：", features.shape)

    print("\n所有图片特征提取完成！")


if __name__ == "__main__":
    main()


import os
import json
import torch
import numpy as np
from transformers import ChineseCLIPProcessor, ChineseCLIPModel


# ==========================================
# 1. 路径和运行设备
# ==========================================

MODEL_PATH = (
    r"modelscope_cache\models\AI-ModelScope--chinese-clip-vit-base-patch16"
    r"\snapshots\master"
)

FEATURE_DIR = "feature_database"

IMAGE_FEATURE_PATH = os.path.join(
    FEATURE_DIR, "test_features.npy"
)

METADATA_PATH = os.path.join(
    FEATURE_DIR, "test_metadata.json"
)

device = "cuda" if torch.cuda.is_available() else "cpu"


# ==========================================
# 2. 加载 Chinese-CLIP 模型
# ==========================================

def load_model():

    print("正在加载 Chinese-CLIP 模型...")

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
    print("运行设备：", device)

    return processor, model


# ==========================================
# 3. 提取文本特征
# ==========================================

def extract_text_feature(processor, model, text):

    # 使用处理器将中文文字转换为模型输入
    inputs = processor(
        text=[text],
        return_tensors="pt",
        padding=True
    )

    # 将输入数据移动到运行设备
    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    with torch.no_grad():

        # 获取文本编码器输出
        text_outputs = model.text_model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs.get("attention_mask")
        )

        # 获取最后一层隐藏状态
        last_hidden_state = text_outputs.last_hidden_state

        # 找到 EOS 结束标记的位置
        input_ids = inputs["input_ids"]
        eos_positions = input_ids.argmax(dim=-1)

        batch_indices = torch.arange(
            input_ids.shape[0],
            device=device
        )

        # 提取结束标记对应的特征
        pooled_output = last_hidden_state[
            batch_indices,
            eos_positions
        ]

        # 映射到图文共同特征空间
        text_feature = model.text_projection(
            pooled_output
        )

        # 特征归一化
        text_feature = text_feature / text_feature.norm(
            dim=-1,
            keepdim=True
        ).clamp(min=1e-12)

    text_feature = text_feature.cpu().numpy()[0]

    return text_feature


# ==========================================
# 4. 加载图片特征数据库
# ==========================================

def load_database():

    print("正在加载图片特征数据库...")

    if not os.path.exists(IMAGE_FEATURE_PATH):
        raise FileNotFoundError(
            "找不到图片特征文件：" + IMAGE_FEATURE_PATH
        )

    if not os.path.exists(METADATA_PATH):
        raise FileNotFoundError(
            "找不到图片信息文件：" + METADATA_PATH
        )

    image_features = np.load(IMAGE_FEATURE_PATH)

    with open(
        METADATA_PATH,
        "r",
        encoding="utf-8"
    ) as f:

        metadata = json.load(f)

    image_paths = metadata["paths"]
    image_labels = metadata["labels"]

    if len(image_features) != len(image_paths):
        raise ValueError(
            "图片特征数量与图片路径数量不一致！"
        )

    if len(image_paths) != len(image_labels):
        raise ValueError(
            "图片路径数量与类别标签数量不一致！"
        )

    if image_features.ndim != 2:
        raise ValueError(
            "图片特征矩阵格式错误！"
        )

    print("数据库加载成功！")
    print("图片数量：", len(image_paths))
    print("特征维度：", image_features.shape[1])

    return image_features, image_paths, image_labels


# ==========================================
# 5. CLIP Top-K 图像检索
# ==========================================

def search_images(
    text,
    processor,
    model,
    image_features,
    image_paths,
    image_labels,
    top_k=5
):

    print("\n正在提取查询文字特征...")

    # 提取文字向量
    text_feature = extract_text_feature(
        processor,
        model,
        text
    )

    # 检查图文特征维度是否一致
    if image_features.shape[1] != len(text_feature):
        raise ValueError(
            f"特征维度不一致：图片 {image_features.shape[1]}，"
            f"文字 {len(text_feature)}"
        )

    # 计算余弦相似度
    similarities = np.dot(
        image_features,
        text_feature
    )

    # 获取相似度最高的 Top-K 图片
    top_indices = np.argsort(
        similarities
    )[::-1][:top_k]

    print("\n========== CLIP 检索结果 ==========")
    print("查询内容：", text)
    print("返回图片数量：", len(top_indices))

    results = []

    for rank, index in enumerate(
        top_indices,
        start=1
    ):

        path = image_paths[index]
        label = image_labels[index]
        score = float(similarities[index])

        result = {
            "rank": rank,
            "path": path,
            "label": label,
            "similarity": score
        }

        results.append(result)

        print(f"\n第 {rank} 名")
        print("图片路径：", path)
        print("图片类别：", label)
        print("相似度：", f"{score:.4f}")

    return results


# ==========================================
# 6. 主程序
# ==========================================

def main():

    print("=" * 45)
    print("       CLIP 自适应图像检索系统")
    print("=" * 45)

    # 加载模型
    processor, model = load_model()

    # 加载图片数据库
    image_features, image_paths, image_labels = (
        load_database()
    )

    print("\n系统启动成功！")
    print("请输入中文检索内容。")
    print("输入 q 退出程序。")

    while True:

        text = input(
            "\n请输入检索内容："
        ).strip()

        if text.lower() == "q":
            print("系统已退出。")
            break

        if not text:
            print("检索内容不能为空！")
            continue

        try:

            search_images(
                text=text,
                processor=processor,
                model=model,
                image_features=image_features,
                image_paths=image_paths,
                image_labels=image_labels,
                top_k=5
            )

        except Exception as e:

            print("\n检索失败：")
            print(type(e).__name__, str(e))


# ==========================================
# 7. 程序入口
# ==========================================

if __name__ == "__main__":
    main()

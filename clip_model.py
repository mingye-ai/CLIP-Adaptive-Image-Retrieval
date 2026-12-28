
import os
import torch
from PIL import Image
from transformers import ChineseCLIPProcessor, ChineseCLIPModel

# 模型路径
MODEL_PATH = os.path.abspath(
    r"modelscope_cache\models\AI-ModelScope--chinese-clip-vit-base-patch16\snapshots\master"
)

print("正在加载 Chinese-CLIP 模型...")

device = "cuda" if torch.cuda.is_available() else "cpu"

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


def calculate_similarity(image_paths, text):
    images = [Image.open(path).convert("RGB") for path in image_paths]

    inputs = processor(
        text=[text] * len(images),
        images=images,
        return_tensors="pt",
        padding=True
    )

    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)

        image_features = outputs.image_embeds
        text_features = outputs.text_embeds

        image_features = image_features / image_features.norm(
            dim=-1, keepdim=True
        )
        text_features = text_features / text_features.norm(
            dim=-1, keepdim=True
        )

        similarities = image_features @ text_features.T

    return similarities.squeeze(1).cpu().tolist()


if __name__ == "__main__":
    print("\nChinese-CLIP 测试程序已准备完成。")
    print("下一步将建立图片数据库并测试图文检索。")

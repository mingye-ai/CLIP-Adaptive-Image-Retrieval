
import os
from modelscope import snapshot_download

# 模型保存位置
model_dir = os.path.abspath(
    "./models/chinese-clip"
)

print("开始从 ModelScope 下载 Chinese-CLIP...")
print("保存位置：", model_dir)

try:
    path = snapshot_download(
        "AI-ModelScope/chinese-clip-vit-base-patch16",
        cache_dir="./modelscope_cache"
    )

    print("\n模型下载成功！")
    print("模型实际位置：", path)

except Exception as e:
    print("\n模型下载失败：")
    print(e)

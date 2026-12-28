
import os
import json
import base64
import mimetypes

from dotenv import load_dotenv
from openai import OpenAI

# 读取项目根目录下的 .env
load_dotenv()

API_KEY = os.getenv("DASHSCOPE_API_KEY")
BASE_URL = os.getenv("DASHSCOPE_BASE_URL")

if not API_KEY or not BASE_URL:
    raise ValueError("没有读取到 API Key 或 Base URL，请检查 .env 文件！")

# 初始化百炼 OpenAI 兼容客户端
client = OpenAI(
    api_key=API_KEY,
    base_url=BASE_URL,
    timeout=90.0
)

MODEL_NAME = "qwen3-vl-plus"


def get_test_image():
    """从测试集元数据中自动读取第一张图片。"""

    metadata_path = os.path.join(
        "feature_database", "test_metadata.json"
    )

    if not os.path.exists(metadata_path):
        raise FileNotFoundError(
            f"找不到测试集元数据：{metadata_path}"
        )

    with open(metadata_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    image_paths = metadata["paths"]

    if not image_paths:
        raise ValueError("测试集图片列表为空！")

    image_path = image_paths[0]

    if not os.path.isabs(image_path):
        image_path = os.path.abspath(image_path)

    if not os.path.exists(image_path):
        raise FileNotFoundError(
            f"找不到测试图片：{image_path}"
        )

    return image_path


def image_to_base64(image_path):
    """将本地图片转换为 Base64。"""

    mime_type, _ = mimetypes.guess_type(image_path)

    if not mime_type or not mime_type.startswith("image/"):
        mime_type = "image/jpeg"

    with open(image_path, "rb") as f:
        image_data = base64.b64encode(f.read()).decode("utf-8")

    return f"data:{mime_type};base64,{image_data}"


def main():
    print("=" * 45)
    print("       通义千问视觉模型测试")
    print("=" * 45)

    try:
        image_path = get_test_image()
        print("测试图片：", image_path)

        image_url = image_to_base64(image_path)

        print("\n正在调用通义千问视觉模型...")
        print("模型名称：", MODEL_NAME)

        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": image_url
                            }
                        },
                        {
                            "type": "text",
                            "text": (
                                "请仔细观察这张图片，"
                                "判断图片中最主要的物体是什么。"
                                "请用中文回答，并简要说明判断依据。"
                            )
                        }
                    ]
                }
            ]
        )

        result = response.choices[0].message.content

        print("\n========== 模型识别结果 ==========")
        print(result)

        if response.usage:
            print("\n输入 Token：", response.usage.prompt_tokens)
            print("输出 Token：", response.usage.completion_tokens)

        print("\n通义千问视觉模型调用成功！")

    except Exception as e:
        print("\n模型调用失败！")
        print("错误类型：", type(e).__name__)
        print("错误信息：", str(e))


if __name__ == "__main__":
    main()

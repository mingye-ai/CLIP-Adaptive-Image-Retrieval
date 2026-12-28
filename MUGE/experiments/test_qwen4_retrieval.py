
# -*- coding: utf-8 -*-
"""
Qwen4-35B-A3B 多图检索测试
使用 CLIP 自适应候选图片，让 Qwen4 选择最符合文本的一张。
"""

import os
import json
import base64
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI


# =====================================================
# 1. 路径和模型配置
# =====================================================

ROOT = Path(__file__).resolve().parents[2]

ENV_PATH = ROOT / ".env"

GT_PATH = ROOT / "MUGE" / "valid_texts.jsonl"

IMAGE_DIR = (
    ROOT / "MUGE" / "experiments" / "qwen_test_images"
)

# 本次测试的查询ID
TEXT_ID = 248859

# 老师指定的模型
MODEL_NAME = "qwen4-35b-a3b"


# =====================================================
# 2. 读取环境变量
# =====================================================

load_dotenv(ENV_PATH)

API_KEY = os.getenv("DASHSCOPE_API_KEY")
BASE_URL = os.getenv("DASHSCOPE_BASE_URL")

if not API_KEY:
    raise ValueError(
        "没有读取到 DASHSCOPE_API_KEY，请检查项目根目录的 .env 文件"
    )

if not BASE_URL:
    raise ValueError(
        "没有读取到 DASHSCOPE_BASE_URL，请检查项目根目录的 .env 文件"
    )

client = OpenAI(
    api_key=API_KEY,
    base_url=BASE_URL,
    timeout=120.0
)


# =====================================================
# 3. 读取查询文本
# =====================================================

def get_query_text(text_id):

    if not GT_PATH.exists():
        raise FileNotFoundError(
            "找不到标注文件：" + str(GT_PATH)
        )

    with open(GT_PATH, "r", encoding="utf-8") as f:

        for line in f:

            if not line.strip():
                continue

            item = json.loads(line)

            if int(item["text_id"]) == int(text_id):
                return item["text"]

    raise ValueError(
        "没有找到查询文本：" + str(text_id)
    )


# =====================================================
# 4. 读取候选图片
# =====================================================

def get_candidate_images(text_id):

    pattern = "text_{}_rank_*.jpg".format(text_id)

    paths = list(IMAGE_DIR.glob(pattern))

    # 按候选排名排序
    paths.sort(
        key=lambda p: int(
            p.stem.split("_rank_")[1].split("_")[0]
        )
    )

    if not paths:
        raise FileNotFoundError(
            "没有找到候选图片：" + pattern
        )

    return paths


# =====================================================
# 5. 图片转换为 Base64
# =====================================================

def image_to_data_url(image_path):

    with open(image_path, "rb") as f:

        image_data = base64.b64encode(
            f.read()
        ).decode("utf-8")

    return "data:image/jpeg;base64," + image_data


# =====================================================
# 6. 调用 Qwen4
# =====================================================

def main():

    print("=" * 60)
    print("Qwen4-35B-A3B 多图检索测试")
    print("=" * 60)

    # 读取查询文本
    query_text = get_query_text(TEXT_ID)

    # 读取候选图片
    image_paths = get_candidate_images(TEXT_ID)

    print("查询ID：", TEXT_ID)
    print("查询文本：", query_text)
    print("候选图片数量：", len(image_paths))

    # 构造多模态消息
    content = []

    content.append({
        "type": "text",
        "text": (
            "你是一个图文检索评估助手。\n"
            "现在有一个中文文本查询，以及多张候选图片。\n"
            "请判断哪一张图片与文本描述最匹配。\n"
            "请综合考虑图片中的主要物体、场景和语义。\n"
            "只能从提供的候选图片中选择。\n"
            "请仔细比较所有候选图片。\n"
            "最终只返回最匹配图片的排名数字。\n"
            "例如：1\n"
            "不要输出解释或其他内容。\n\n"
            "查询文本：" + query_text + "\n"
            "下面按照排名顺序提供候选图片："
        )
    })

    # 逐张添加候选图片
    for rank, image_path in enumerate(image_paths, start=1):

        print(
            "准备图片：",
            rank,
            image_path.name
        )

        data_url = image_to_data_url(image_path)

        content.append({
            "type": "text",
            "text": "候选图片排名：{}".format(rank)
        })

        content.append({
            "type": "image_url",
            "image_url": {
                "url": data_url
            }
        })

    # =================================================
    # 7. 请求 Qwen4
    # =================================================

    print("\n正在请求 Qwen4，请稍等……")

    response = client.chat.completions.create(

        model=MODEL_NAME,

        messages=[
            {
                "role": "user",
                "content": content
            }
        ],

        temperature=0.1,

        # 增加输出 Token 上限
        max_tokens=512,

        # 关闭深度思考模式
        extra_body={
            "enable_thinking": False
        }
    )

    # =================================================
    # 8. 读取模型回答
    # =================================================

    choice = response.choices[0]

    message = choice.message

    answer = message.content

    print("\n" + "=" * 60)
    print("Qwen4 返回结果")
    print("=" * 60)

    print("结束原因：", choice.finish_reason)

    print("原始回答：", repr(answer))

    if answer and answer.strip():

        print("\n模型最终回答：")
        print(answer)

    else:

        print("\n警告：模型没有返回可见文本。")

        if getattr(message, "reasoning_content", None):
            print("检测到思考内容字段，但没有最终文本回答。")

    # =================================================
    # 9. 输出统计信息
    # =================================================

    print("\n" + "=" * 60)
    print("本次测试统计")
    print("=" * 60)

    print("模型名称：", MODEL_NAME)
    print("查询ID：", TEXT_ID)
    print("候选图片数量：", len(image_paths))
    print("实际输入图片数量：", len(image_paths))

    if response.usage:

        print(
            "输入 Token：",
            response.usage.prompt_tokens
        )

        print(
            "输出 Token：",
            response.usage.completion_tokens
        )

    if answer and answer.strip():

        print("\nQwen4 已返回文本结果。")

    else:

        print("\n本次调用成功，但尚未得到有效的最终答案。")

    print("=" * 60)


# =====================================================
# 10. 程序入口
# =====================================================

if __name__ == "__main__":
    main()

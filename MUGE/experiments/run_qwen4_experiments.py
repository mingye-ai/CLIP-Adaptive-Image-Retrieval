
# -*- coding: utf-8 -*-
"""
MUGE + Chinese-CLIP + Qwen4-35B-A3B 正式评估程序

实验一：固定 Top-5
实验二：自适应候选数量

功能：
1. 从 MUGE LMDB 读取候选图片
2. 调用阿里云百炼 Qwen4-35B-A3B
3. 判断 Qwen4 选择的图片是否正确
4. 统计最终准确率、候选命中率、平均图片数和 Token
5. JSONL 实时保存结果
6. 支持断点续跑
"""

import os
import re
import json
import time
import base64
from pathlib import Path

import lmdb
from dotenv import load_dotenv
from openai import OpenAI


# =====================================================
# 1. 项目路径
# =====================================================

ROOT = Path(__file__).resolve().parents[2]

ENV_PATH = ROOT / ".env"

# MUGE 验证集真实标注
GT_PATH = ROOT / "MUGE" / "valid_texts.jsonl"

# 验证集图片 LMDB
LMDB_PATH = (
    ROOT / "MUGE" / "MUGE" / "lmdb" / "valid" / "imgs"
)

# Chinese-CLIP 固定 Top-5 结果
FIXED_PREDICTION_PATH = (
    ROOT / "MUGE" / "experiments" /
    "zero_shot_valid" / "valid_predictions_top5.jsonl"
)

# Chinese-CLIP 自适应候选结果
ADAPTIVE_PREDICTION_PATH = (
    ROOT / "MUGE" / "experiments" /
    "zero_shot_valid" / "valid_predictions_adaptive.jsonl"
)

# Qwen4 实验结果目录
RESULT_DIR = (
    ROOT / "MUGE" / "experiments" / "qwen_results"
)

os.makedirs(RESULT_DIR, exist_ok=True)


# =====================================================
# 2. 实验参数
# =====================================================

MODEL_NAME = "qwen4-35b-a3b"

# 第一次先测试每组5条。
# 测试成功后改成0，表示处理全部查询。
MAX_QUERIES = 0

# 两次 API 请求之间的间隔（秒）
REQUEST_INTERVAL = 0.5

# API 超时时间
API_TIMEOUT = 120.0

# 最大输出 Token
MAX_TOKENS = 512


# =====================================================
# 3. 加载百炼 API
# =====================================================

load_dotenv(ENV_PATH)

API_KEY = os.getenv("DASHSCOPE_API_KEY")
BASE_URL = os.getenv("DASHSCOPE_BASE_URL")

if not API_KEY:
    raise ValueError(
        "没有读取到 DASHSCOPE_API_KEY，请检查项目根目录 .env"
    )

if not BASE_URL:
    raise ValueError(
        "没有读取到 DASHSCOPE_BASE_URL，请检查项目根目录 .env"
    )

client = OpenAI(
    api_key=API_KEY,
    base_url=BASE_URL,
    timeout=API_TIMEOUT
)


# =====================================================
# 4. 读取 MUGE 真实标注
# =====================================================

def load_ground_truth():

    print("\n正在读取 MUGE 真实标注……")

    ground_truth = {}

    with open(GT_PATH, "r", encoding="utf-8") as f:

        for line in f:

            if not line.strip():
                continue

            item = json.loads(line)

            text_id = str(item["text_id"])

            ground_truth[text_id] = {
                "text": item["text"],
                "image_ids": [
                    str(x) for x in item["image_ids"]
                ]
            }

    print("真实标注数量：", len(ground_truth))

    return ground_truth


# =====================================================
# 5. 读取 CLIP 检索结果
# =====================================================

def load_predictions(path):

    if not path.exists():
        raise FileNotFoundError(
            "找不到 CLIP 检索结果：" + str(path)
        )

    records = []

    with open(path, "r", encoding="utf-8") as f:

        for line in f:

            if not line.strip():
                continue

            item = json.loads(line)

            records.append(item)

    print(
        "读取 CLIP 结果：{}，数量：{}".format(
            path.name, len(records)
        )
    )

    return records


# =====================================================
# 6. 读取已经完成的查询
# =====================================================

def load_completed(output_path):

    completed = {}

    if not output_path.exists():
        return completed

    with open(output_path, "r", encoding="utf-8") as f:

        for line in f:

            if not line.strip():
                continue

            try:
                item = json.loads(line)

                if item.get("status") == "success":

                    completed[str(item["text_id"])] = item

            except Exception:
                continue

    return completed


# =====================================================
# 7. 从 LMDB 获取图片
# =====================================================

def get_image_data(txn, image_id):

    key = str(image_id).encode("utf-8")

    image_data = txn.get(key)

    if image_data is None:
        raise FileNotFoundError(
            "LMDB 中不存在图片：" + str(image_id)
        )

    # MUGE 图片数据采用 Base64 编码
    image_bytes = base64.urlsafe_b64decode(image_data)

    image_base64 = base64.b64encode(
        image_bytes
    ).decode("utf-8")

    return "data:image/jpeg;base64," + image_base64


# =====================================================
# 8. 解析 Qwen4 返回的排名
# =====================================================

def parse_rank(answer, candidate_count):

    if not answer:
        return None

    # 允许回答：1、排名1、第1张图片等
    match = re.search(
        r"(?<!\d)(\d+)(?!\d)",
        str(answer)
    )

    if not match:
        return None

    rank = int(match.group(1))

    if 1 <= rank <= candidate_count:
        return rank

    return None


# =====================================================
# 9. 调用 Qwen4 进行图文匹配
# =====================================================

def ask_qwen4(query_text, image_ids, txn):

    content = []

    prompt = (
        "你是一个专业的中文图文检索评估助手。\n"
        "我会提供一个中文文本查询和多张候选图片。\n"
        "请仔细观察所有候选图片，判断哪张图片与查询文本的语义最匹配。\n"
        "只能从我提供的候选图片中选择，不允许选择其他图片。\n"
        "请综合考虑商品名称、主要物体、场景和图像内容。\n"
        "不要因为图片排名靠前就直接选择它。\n"
        "请比较所有图片后再作出判断。\n"
        "最终只输出最匹配图片的排名数字。\n"
        "例如：1\n\n"
        "文本查询：" + query_text + "\n"
        "下面是候选图片："
    )

    content.append({
        "type": "text",
        "text": prompt
    })

    # 依次加入候选图片
    for rank, image_id in enumerate(image_ids, start=1):

        data_url = get_image_data(txn, image_id)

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

    response = client.chat.completions.create(

        model=MODEL_NAME,

        messages=[
            {
                "role": "user",
                "content": content
            }
        ],

        temperature=0.1,

        max_tokens=MAX_TOKENS,

        extra_body={
            "enable_thinking": False
        }
    )

    choice = response.choices[0]

    answer = choice.message.content

    rank = parse_rank(answer, len(image_ids))

    usage = response.usage

    prompt_tokens = (
        usage.prompt_tokens if usage else 0
    )

    completion_tokens = (
        usage.completion_tokens if usage else 0
    )

    return {
        "answer": answer,
        "rank": rank,
        "finish_reason": choice.finish_reason,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens
    }


# =====================================================
# 10. 执行一组实验
# =====================================================

def run_experiment(
    experiment_name,
    prediction_path,
    output_filename,
    error_filename,
    ground_truth,
    env
):

    print("\n")
    print("=" * 65)
    print("开始实验：", experiment_name)
    print("=" * 65)

    predictions = load_predictions(prediction_path)

    if MAX_QUERIES > 0:
        predictions = predictions[:MAX_QUERIES]

    output_path = RESULT_DIR / output_filename
    error_path = RESULT_DIR / error_filename

    # 读取断点
    completed = load_completed(output_path)

    print("本次计划查询数：", len(predictions))
    print("已经完成数量：", len(completed))
    print("待处理数量：", sum(
        1 for p in predictions
        if str(p["text_id"]) not in completed
    ))

    success_count = 0
    error_count = 0

    # 追加写入，支持中断后续跑
    with open(
        output_path, "a", encoding="utf-8"
    ) as output_file, open(
        error_path, "a", encoding="utf-8"
    ) as error_file:

        for index, prediction in enumerate(
            predictions, start=1
        ):

            text_id = str(prediction["text_id"])

            # 已经成功处理过的查询自动跳过
            if text_id in completed:

                print(
                    "[跳过] {} 已经完成".format(text_id)
                )

                continue

            if text_id not in ground_truth:

                print(
                    "[错误] 找不到真实标注：", text_id
                )

                error_file.write(
                    json.dumps({
                        "text_id": text_id,
                        "error": "missing_ground_truth"
                    }, ensure_ascii=False) + "\n"
                )

                error_file.flush()

                error_count += 1
                continue

            gt = ground_truth[text_id]

            query_text = gt["text"]

            candidate_ids = [
                str(x) for x in prediction["image_ids"]
            ]

            if not candidate_ids:

                error_file.write(
                    json.dumps({
                        "text_id": text_id,
                        "error": "empty_candidates"
                    }, ensure_ascii=False) + "\n"
                )

                error_file.flush()

                error_count += 1
                continue

            # 防止错误数据超过5张
            if len(candidate_ids) > 5:

                candidate_ids = candidate_ids[:5]

            print("\n[{}/{}] 查询ID：{}".format(
                index, len(predictions), text_id
            ))

            print("查询文本：", query_text)

            print("候选图片数量：", len(candidate_ids))

            # CLIP 候选是否包含至少一张正确图片
            candidate_hit = any(
                image_id in gt["image_ids"]
                for image_id in candidate_ids
            )

            try:

                # 一个查询使用一个只读事务
                with env.begin(write=False) as txn:

                    result = ask_qwen4(
                        query_text,
                        candidate_ids,
                        txn
                    )

                selected_rank = result["rank"]

                if selected_rank is None:

                    raise ValueError(
                        "Qwen4 没有返回有效排名，原始回答：{}".format(
                            repr(result["answer"])
                        )
                    )

                selected_image_id = candidate_ids[
                    selected_rank - 1
                ]

                correct = (
                    selected_image_id in gt["image_ids"]
                )

                record = {
                    "status": "success",
                    "experiment": experiment_name,
                    "text_id": text_id,
                    "text": query_text,
                    "candidate_count": len(candidate_ids),
                    "candidate_image_ids": candidate_ids,
                    "ground_truth_image_ids": gt["image_ids"],
                    "candidate_hit": candidate_hit,
                    "selected_rank": selected_rank,
                    "selected_image_id": selected_image_id,
                    "correct": correct,
                    "raw_answer": result["answer"],
                    "finish_reason": result["finish_reason"],
                    "prompt_tokens": result["prompt_tokens"],
                    "completion_tokens": result["completion_tokens"]
                }

                # 每完成一条就立即保存
                output_file.write(
                    json.dumps(
                        record,
                        ensure_ascii=False
                    ) + "\n"
                )

                output_file.flush()

                completed[text_id] = record

                success_count += 1

                print("Qwen4 选择排名：", selected_rank)

                print("选择图片ID：", selected_image_id)

                print(
                    "CLIP候选命中：",
                    "是" if candidate_hit else "否"
                )

                print(
                    "Qwen4判断：",
                    "正确" if correct else "错误"
                )

                print(
                    "Token：",
                    result["prompt_tokens"],
                    "/",
                    result["completion_tokens"]
                )

            except Exception as e:

                error_record = {
                    "text_id": text_id,
                    "text": query_text,
                    "candidate_image_ids": candidate_ids,
                    "error": repr(e)
                }

                error_file.write(
                    json.dumps(
                        error_record,
                        ensure_ascii=False
                    ) + "\n"
                )

                error_file.flush()

                error_count += 1

                print("[处理失败]", repr(e))

            time.sleep(REQUEST_INTERVAL)

    # =================================================
    # 11. 统计实验结果
    # =================================================

    print("\n")
    print("-" * 65)
    print("实验阶段结束：", experiment_name)

    records = list(
        load_completed(output_path).values()
    )

    total = len(records)

    if total == 0:

        print("没有成功完成的查询。")

        return

    correct_count = sum(
        1 for r in records if r["correct"]
    )

    candidate_hit_count = sum(
        1 for r in records if r["candidate_hit"]
    )

    total_images = sum(
        r["candidate_count"] for r in records
    )

    total_prompt_tokens = sum(
        r["prompt_tokens"] for r in records
    )

    total_completion_tokens = sum(
        r["completion_tokens"] for r in records
    )

    accuracy = correct_count / total * 100

    candidate_accuracy = (
        candidate_hit_count / total * 100
    )

    average_images = total_images / total

    average_prompt_tokens = (
        total_prompt_tokens / total
    )

    average_completion_tokens = (
        total_completion_tokens / total
    )

    summary = {
        "experiment": experiment_name,
        "successful_queries": total,
        "correct_queries": correct_count,
        "qwen_accuracy_percent": round(accuracy, 2),
        "clip_candidate_hit_percent": round(
            candidate_accuracy, 2
        ),
        "average_images_per_query": round(
            average_images, 4
        ),
        "total_images_sent": total_images,
        "average_prompt_tokens": round(
            average_prompt_tokens, 2
        ),
        "average_completion_tokens": round(
            average_completion_tokens, 2
        ),
        "total_errors_this_run": error_count
    }

    summary_path = RESULT_DIR / (
        output_filename.replace(
            "_results.jsonl", "_summary.json"
        )
    )

    with open(
        summary_path, "w", encoding="utf-8"
    ) as f:

        json.dump(
            summary,
            f,
            ensure_ascii=False,
            indent=4
        )

    print("\n最终统计：")

    print("成功查询数：", total)

    print("正确查询数：", correct_count)

    print(
        "Qwen4最终准确率：{:.2f}%".format(
            accuracy
        )
    )

    print(
        "CLIP候选命中率：{:.2f}%".format(
            candidate_accuracy
        )
    )

    print(
        "平均输入图片数量：{:.4f}".format(
            average_images
        )
    )

    print("总输入图片数：", total_images)

    print(
        "平均输入Token：{:.2f}".format(
            average_prompt_tokens
        )
    )

    print(
        "平均输出Token：{:.2f}".format(
            average_completion_tokens
        )
    )

    print("本次错误数量：", error_count)

    print("结果文件：", output_path)

    print("统计文件：", summary_path)

    print("-" * 65)


# =====================================================
# 12. 主程序
# =====================================================

def main():

    print("=" * 65)
    print("MUGE + Chinese-CLIP + Qwen4-35B-A3B")
    print("固定Top-5与自适应候选正式评估")
    print("=" * 65)

    print("项目目录：", ROOT)

    print("模型名称：", MODEL_NAME)

    print("测试数量：", MAX_QUERIES)

    # 检查关键文件
    required_paths = [
        GT_PATH,
        LMDB_PATH,
        FIXED_PREDICTION_PATH,
        ADAPTIVE_PREDICTION_PATH
    ]

    for path in required_paths:

        if not path.exists():

            raise FileNotFoundError(
                "找不到必要文件或目录：" + str(path)
            )

    ground_truth = load_ground_truth()

    print("\n正在打开 MUGE 图片 LMDB……")

    env = lmdb.open(
        str(LMDB_PATH),
        readonly=True,
        create=False,
        lock=False,
        readahead=False,
        meminit=False
    )

    try:

        # 实验一：固定 Top-5
        run_experiment(
            experiment_name="固定Top-5",
            prediction_path=FIXED_PREDICTION_PATH,
            output_filename="fixed_top5_results.jsonl",
            error_filename="fixed_top5_errors.jsonl",
            ground_truth=ground_truth,
            env=env
        )

        # 实验二：自适应候选
        run_experiment(
            experiment_name="自适应候选",
            prediction_path=ADAPTIVE_PREDICTION_PATH,
            output_filename="adaptive_results.jsonl",
            error_filename="adaptive_errors.jsonl",
            ground_truth=ground_truth,
            env=env
        )

    finally:

        env.close()

    print("\n")
    print("=" * 65)
    print("两组实验执行结束！")
    print("结果目录：", RESULT_DIR)
    print("=" * 65)


if __name__ == "__main__":
    main()

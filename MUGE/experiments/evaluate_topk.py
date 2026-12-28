
import os
import json

ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)

# 注意：valid_texts.jsonl 位于外层 MUGE 文件夹
GROUND_TRUTH_PATH = os.path.join(
    ROOT, "MUGE", "valid_texts.jsonl"
)

PREDICTION_PATH = os.path.join(
    ROOT, "MUGE", "experiments",
    "zero_shot_valid", "valid_predictions_top5.jsonl"
)


def load_jsonl(path):
    data = []

    if not os.path.exists(path):
        raise FileNotFoundError("找不到文件：" + path)

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line))

    return data


def main():
    print("=" * 50)
    print("MUGE 固定 Top-K 准确率评估")
    print("=" * 50)

    print("\n真实标注文件：", GROUND_TRUTH_PATH)
    print("预测结果文件：", PREDICTION_PATH)

    ground_truth = load_jsonl(GROUND_TRUTH_PATH)
    predictions = load_jsonl(PREDICTION_PATH)

    print("\n真实标注数量：", len(ground_truth))
    print("预测结果数量：", len(predictions))

    gt_dict = {}

    for item in ground_truth:
        text_id = str(item["text_id"])
        image_ids = set(str(x) for x in item["image_ids"])
        gt_dict[text_id] = image_ids

    total = 0
    correct = 0
    missing = 0

    for item in predictions:
        text_id = str(item["text_id"])
        predicted_ids = set(
            str(x) for x in item["image_ids"]
        )

        if text_id not in gt_dict:
            missing += 1
            continue

        total += 1

        if predicted_ids & gt_dict[text_id]:
            correct += 1

    accuracy = correct / total * 100 if total else 0

    print("\n" + "=" * 50)
    print("固定 Top-K 评估结果")
    print("=" * 50)

    print("有效查询数量：", total)
    print("正确查询数量：", correct)
    print("未匹配文本数量：", missing)
    print("准确率 a：{:.2f}%".format(accuracy))

    print("\n评估完成！")


if __name__ == "__main__":
    main()

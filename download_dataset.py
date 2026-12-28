
import os
from torchvision.datasets import CIFAR10

# 华为云国内镜像
CIFAR10.url = (
    "https://mindspore-website.obs.cn-north-4.myhuaweicloud.com/"
    "notebook/datasets/cifar-10-python.tar.gz"
)

BASE_DIR = "dataset"
TRAIN_DIR = os.path.join(BASE_DIR, "train")
TEST_DIR = os.path.join(BASE_DIR, "test")

CLASS_NAMES = {
    0: "飞机",
    1: "汽车",
    2: "鸟",
    3: "猫",
    4: "鹿",
    5: "狗",
    6: "青蛙",
    7: "马",
    8: "船",
    9: "卡车"
}


def save_images(dataset, output_dir, per_class, prefix):
    counts = {i: 0 for i in range(10)}

    for image, label in dataset:
        if counts[label] >= per_class:
            continue

        class_name = CLASS_NAMES[label]
        class_dir = os.path.join(output_dir, class_name)
        os.makedirs(class_dir, exist_ok=True)

        filename = f"{prefix}_{label}_{counts[label]:03d}.jpg"
        image.save(
            os.path.join(class_dir, filename),
            quality=95
        )

        counts[label] += 1

        if all(counts[i] >= per_class for i in range(10)):
            break

    return counts


if __name__ == "__main__":
    print("=" * 45)
    print("CIFAR-10 华为云镜像下载")
    print("=" * 45)
    print("下载地址：", CIFAR10.url)

    try:
        print("\n正在下载训练数据...")
        train_dataset = CIFAR10(
            root="./cifar10_cache",
            train=True,
            download=True
        )

        print("\n正在下载测试数据...")
        test_dataset = CIFAR10(
            root="./cifar10_cache",
            train=False,
            download=True
        )

        print("\n数据集下载成功！")

        print("\n正在生成100张参数调整图片...")
        train_counts = save_images(
            train_dataset, TRAIN_DIR, 10, "train"
        )

        print("\n正在生成300张测试图片...")
        test_counts = save_images(
            test_dataset, TEST_DIR, 30, "test"
        )

        print("\n数据集准备完成！")
        print("参数调整图片数量：", sum(train_counts.values()))
        print("测试图片数量：", sum(test_counts.values()))

        print("\n各类别测试图片数量：")
        for label, name in CLASS_NAMES.items():
            print(name, ":", test_counts[label])

    except Exception as e:
        print("\n下载或处理失败：")
        print(repr(e))


# 基于 Chinese-CLIP 与 Qwen4 的自适应图像检索系统

## 1. 项目简介

本项目基于 Chinese-CLIP 和 Qwen4 API，构建文本到图像的检索系统。

系统首先利用 Chinese-CLIP 提取文本与图像特征，通过向量相似度计算召回候选图片，再调用 Qwen4 对候选图片进行语义判断，输出最终检索结果。

项目实现了固定 Top-K 检索和自适应候选检索两种方案，并在 MUGE 验证集上进行了实验对比。

## 2. 核心功能

- 基于 Chinese-CLIP 实现中文文本与图像的跨模态特征提取。
- 基于向量相似度实现文本到图像的候选召回。
- 接入 Qwen4 API，对候选图片进行进一步语义判断。
- 实现固定 Top-K 和自适应候选检索策略。
- 使用 LMDB 管理图片数据，支持按图片 ID 读取原图。
- 使用 Streamlit 构建交互式图像检索界面。
- 统计检索准确率、候选命中率、图片输入量和 Token 消耗。

## 3. 技术栈

| 类别 | 技术 |
|---|---|
| 编程语言 | Python |
| 深度学习框架 | PyTorch |
| 图文特征模型 | Chinese-CLIP |
| 多模态语义判断 | Qwen4 API |
| 数据管理 | LMDB |
| 数值计算 | NumPy |
| 图像处理 | Pillow |
| Web 界面 | Streamlit |

## 4. 项目结构

```text
CLIP自适应图像检索/
├── Chinese-CLIP/              # Chinese-CLIP 模型源码
├── MUGE/
│   └── experiments/           # MUGE 检索实验代码
├── app.py                     # Streamlit 交互界面
├── clip_model.py              # Chinese-CLIP 模型加载
├── image_database.py          # 图片数据库管理
├── search.py                  # 图像检索功能
├── download_dataset.py        # 数据集下载
├── download_model.py          # 模型下载
├── test_qwen.py               # Qwen API 测试
├── requirements.txt           # 项目依赖
└── .gitignore                 # Git 忽略配置
```

数据集、模型权重、特征缓存和实验结果文件未上传，需要根据项目配置单独准备。

## 5. 实验环境

- Python 3.13
- PyTorch（CPU 版本）
- Transformers
- Chinese-CLIP
- Streamlit

## 6. 运行方式

### 安装依赖

建议先根据 PyTorch 官方 CPU 安装说明安装匹配版本的 PyTorch 和 TorchVision，再安装其他依赖：

```bash
pip install -r requirements.txt
```

### 配置 API Key

在项目根目录创建 `.env` 文件，配置：

```env
DASHSCOPE_API_KEY=你的API_KEY
```

请勿将 `.env` 文件或 API Key 上传到 GitHub。

### 启动系统

```bash
python -m streamlit run app.py
```

## 7. 实验结果

在 MUGE 验证集上进行实验：

- 文本查询数量：5008 条
- 图片数量：29806 张

| 评价指标 | 固定 Top-5 | 自适应候选 |
|---|---:|---:|
| Qwen4 最终准确率 | 56.24% | 54.19% |
| CLIP 候选命中率 | 76.84% | 59.19% |
| 平均输入图片数量 | 5 张 | 1.6972 张 |
| 平均输入 Token | 约 488 | 约 254 |

### 实验分析

与固定 Top-5 方案相比，自适应候选方案：

- 平均输入图片数量减少约 66.06%。
- 平均输入 Token 消耗减少约 48.01%。
- Qwen4 最终准确率为 54.19%，低于固定 Top-5 方案的 56.24%。

实验表明，自适应候选策略能够有效减少多模态模型的图片输入量和 Token 消耗，但候选筛选也会影响最终检索准确率，仍有进一步优化空间。

## 8. 后续优化方向

- 优化自适应候选数量的动态调整策略。
- 提高 CLIP 候选召回率。
- 平衡检索准确率与 API 调用成本。
- 优化图片特征缓存和检索效率。

## 9. 致谢

本项目使用了 Chinese-CLIP 和 MUGE 相关开源资源，感谢相关研究团队提供的模型、数据集及技术支持。

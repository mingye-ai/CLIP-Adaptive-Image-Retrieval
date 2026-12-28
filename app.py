import os
import re
import json
import base64
import mimetypes
import time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image
from dotenv import load_dotenv
from openai import OpenAI
from transformers import ChineseCLIPProcessor, ChineseCLIPModel


# =========================================================
# 1. 项目配置
# =========================================================
st.set_page_config(
    page_title="CLIP 自适应图像检索系统",
    page_icon="🔍",
    layout="wide"
)

PROJECT_DIR = Path(__file__).resolve().parent
FEATURE_DIR = PROJECT_DIR / "feature_database"
MODEL_PATH = (
    PROJECT_DIR / "modelscope_cache" / "models" /
    "AI-ModelScope--chinese-clip-vit-base-patch16" / "snapshots" / "master"
)

GALLERY_FEATURE_PATH = FEATURE_DIR / "caltech101_gallery_features.npy"
GALLERY_META_PATH = FEATURE_DIR / "caltech101_gallery_metadata.json"
TUNE_FEATURE_PATH = FEATURE_DIR / "caltech101_tune_features.npy"
TUNE_META_PATH = FEATURE_DIR / "caltech101_tune_metadata.json"
TEST_FEATURE_PATH = FEATURE_DIR / "caltech101_test_features.npy"
TEST_META_PATH = FEATURE_DIR / "caltech101_test_metadata.json"

RESULT_DIR = PROJECT_DIR / "experiment_results"
RESULT_DIR.mkdir(parents=True, exist_ok=True)
TUNE_RESULT_PATH = RESULT_DIR / "tune_calibration.json"
EXPERIMENT_JSONL = RESULT_DIR / "experiment_progress.jsonl"
EXPERIMENT_CSV = RESULT_DIR / "experiment_results.csv"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
QWEN_MODEL = "qwen3-vl-plus"
MAX_CANDIDATES = 5

load_dotenv(PROJECT_DIR / ".env")
API_KEY = os.getenv("DASHSCOPE_API_KEY")
BASE_URL = os.getenv("DASHSCOPE_BASE_URL")


# =========================================================
# 2. 加载模型和数据
# =========================================================
@st.cache_resource
def load_clip_model():
    processor = ChineseCLIPProcessor.from_pretrained(
        str(MODEL_PATH), local_files_only=True
    )
    model = ChineseCLIPModel.from_pretrained(
        str(MODEL_PATH), local_files_only=True
    )
    model.to(DEVICE)
    model.eval()
    return processor, model


@st.cache_data
def load_feature_set(feature_path, metadata_path):
    if not feature_path.exists():
        raise FileNotFoundError(f"找不到特征文件：{feature_path}")
    if not metadata_path.exists():
        raise FileNotFoundError(f"找不到元数据文件：{metadata_path}")

    features = np.load(feature_path).astype(np.float32)
    with open(metadata_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    paths = metadata["paths"]
    labels = metadata["labels"]

    if len(features) != len(paths) or len(paths) != len(labels):
        raise ValueError(f"{feature_path.name} 中的特征、路径、标签数量不一致")

    return features, paths, labels


def load_all_data():
    gallery = load_feature_set(GALLERY_FEATURE_PATH, GALLERY_META_PATH)
    tune = load_feature_set(TUNE_FEATURE_PATH, TUNE_META_PATH)
    test = load_feature_set(TEST_FEATURE_PATH, TEST_META_PATH)
    return gallery, tune, test


# =========================================================
# 3. CLIP 文本特征和图库检索
# =========================================================
def extract_text_feature(processor, model, text):
    inputs = processor(
        text=[text],
        return_tensors="pt",
        padding=True
    )
    inputs = {k: v.to(DEVICE) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model.text_model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs.get("attention_mask"),
            return_dict=True
        )
        hidden = outputs.last_hidden_state
        # Chinese-CLIP tokenizer 使用最大 token id 位置作为 EOS 位置
        eos_positions = inputs["input_ids"].argmax(dim=-1)
        batch_indices = torch.arange(inputs["input_ids"].shape[0], device=DEVICE)
        pooled = hidden[batch_indices, eos_positions]
        text_features = model.text_projection(pooled)
        text_features = text_features / text_features.norm(
            dim=-1, keepdim=True
        ).clamp(min=1e-12)

    return text_features.cpu().numpy()[0].astype(np.float32)


def retrieve_top5(query, processor, model, gallery_features, gallery_paths, gallery_labels):
    text_feature = extract_text_feature(processor, model, query)
    if gallery_features.shape[1] != len(text_feature):
        raise ValueError("图片特征与文本特征维度不一致")

    similarities = gallery_features @ text_feature
    top_indices = np.argsort(similarities)[::-1][:MAX_CANDIDATES]

    return [
        {
            "rank": rank,
            "path": gallery_paths[int(idx)],
            "label": str(gallery_labels[int(idx)]),
            "similarity": float(similarities[int(idx)])
        }
        for rank, idx in enumerate(top_indices, start=1)
    ]


# =========================================================
# 4. 自适应候选数量
# =========================================================
def select_adaptive(top5, threshold_ratio):
    if not top5:
        return [], 0.0

    top1 = top5[0]["similarity"]
    threshold = max(0.001, abs(top1) * float(threshold_ratio))
    cutoff = top1 - threshold

    selected = [x for x in top5 if x["similarity"] >= cutoff]
    if not selected:
        selected = top5[:1]

    # 强制限制每次不超过5张
    return selected[:MAX_CANDIDATES], threshold


def calibrate_with_tune(processor, model, gallery, tune, ratios):
    gallery_features, gallery_paths, gallery_labels = gallery
    _, tune_paths, tune_labels = tune

    rows = []
    progress = st.progress(0, text="正在使用100张 Tune 数据调整自适应阈值……")

    for i, (path, label) in enumerate(zip(tune_paths, tune_labels)):
        # 使用真实类别名构造查询；标签保持数据集原始类别名称
        query = str(label)
        top5 = retrieve_top5(
            query, processor, model,
            gallery_features, gallery_paths, gallery_labels
        )
        for ratio in ratios:
            selected, _ = select_adaptive(top5, ratio)
            hit = any(x["label"] == str(label) for x in selected)
            rows.append({
                "ratio": float(ratio),
                "query": query,
                "true_label": str(label),
                "candidate_count": len(selected),
                "candidate_hit": bool(hit)
            })
        progress.progress((i + 1) / len(tune_paths))

    summary = []
    for ratio in ratios:
        subset = [r for r in rows if r["ratio"] == float(ratio)]
        coverage = sum(r["candidate_hit"] for r in subset) / len(subset)
        avg_n = sum(r["candidate_count"] for r in subset) / len(subset)
        # 优先保证 Tune 候选覆盖率，再尽量减少候选数
        summary.append({
            "ratio": float(ratio),
            "candidate_coverage": coverage,
            "average_candidates": avg_n
        })

    # 先选覆盖率最高者；覆盖率相同则选平均候选数更少者
    best = sorted(
        summary,
        key=lambda x: (-x["candidate_coverage"], x["average_candidates"])
    )[0]

    result = {
        "selected_ratio": best["ratio"],
        "tune_count": len(tune_paths),
        "tune_summary": summary,
        "method": "Tune 集候选类别覆盖率优先、平均候选数次优"
    }

    with open(TUNE_RESULT_PATH, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    return result


# =========================================================
# 5. 通义千问视觉模型
# =========================================================
def get_qwen_client():
    if not API_KEY:
        raise ValueError("未读取到 DASHSCOPE_API_KEY，请检查项目根目录 .env")
    if not BASE_URL:
        raise ValueError("未读取到 DASHSCOPE_BASE_URL，请检查项目根目录 .env")
    return OpenAI(
        api_key=API_KEY,
        base_url=BASE_URL,
        timeout=120.0,
        max_retries=1
    )


def image_to_data_url(image_path):
    path = Path(image_path)
    if not path.is_absolute():
        path = PROJECT_DIR / path
    if not path.exists():
        raise FileNotFoundError(f"候选图片不存在：{path}")

    mime, _ = mimetypes.guess_type(str(path))
    if not mime or not mime.startswith("image/"):
        mime = "image/jpeg"

    with open(path, "rb") as f:
        encoded = base64.b64encode(f.read()).decode("utf-8")
    return f"data:{mime};base64,{encoded}"


def qwen_rerank(query, candidates):
    if not candidates:
        return [], "没有候选图片", None

    content = []
    for i, candidate in enumerate(candidates, start=1):
        content.append({"type": "text", "text": f"候选图片{i}"})
        content.append({
            "type": "image_url",
            "image_url": {"url": image_to_data_url(candidate["path"])}
        })

    prompt = f"""
你是图像检索评估助手。用户查询：{query}
下面共有{len(candidates)}张候选图片，按候选图片1到{len(candidates)}编号。
请只根据图像实际视觉内容判断与查询最匹配的图片。
请将最匹配的图片排在第一位。允许返回空数组。
严格返回JSON，不要输出Markdown：
{{"ranking":[1,2],"reason":"简短理由"}}
ranking必须是候选图片编号组成的数组，按匹配程度从高到低排列，不得编造编号。
"""
    content.append({"type": "text", "text": prompt})

    response = get_qwen_client().chat.completions.create(
        model=QWEN_MODEL,
        messages=[{"role": "user", "content": content}],
        temperature=0.1,
        max_tokens=400
    )

    answer = response.choices[0].message.content or ""
    match = re.search(r"\{[\s\S]*\}", answer)
    if not match:
        raise ValueError(f"Qwen返回内容无法解析为JSON：{answer}")

    data = json.loads(match.group())
    ranking = data.get("ranking", [])
    if not isinstance(ranking, list):
        raise ValueError("Qwen返回的ranking不是数组")

    ordered = []
    used = set()
    for idx in ranking:
        if isinstance(idx, int) and not isinstance(idx, bool):
            if 1 <= idx <= len(candidates) and idx not in used:
                ordered.append(candidates[idx - 1])
                used.add(idx)

    return ordered, str(data.get("reason", "")), response.usage


# =========================================================
# 6. 实验记录与断点续跑
# =========================================================
def read_completed_records():
    completed = {}
    if EXPERIMENT_JSONL.exists():
        with open(EXPERIMENT_JSONL, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                    completed[(int(row["query_index"]), row["scheme"])] = row
                except Exception:
                    continue
    return completed


def append_record(row):
    with open(EXPERIMENT_JSONL, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def export_records_to_csv():
    records = read_completed_records()
    if not records:
        return None
    df = pd.DataFrame(list(records.values()))
    df = df.sort_values(["query_index", "scheme"])
    df.to_csv(EXPERIMENT_CSV, index=False, encoding="utf-8-sig")
    return df


def run_test_experiment(processor, model, gallery, test, ratio, start_index=0, limit=None):
    gallery_features, gallery_paths, gallery_labels = gallery
    _, test_paths, test_labels = test
    completed = read_completed_records()

    end_index = len(test_paths) if limit is None else min(
        len(test_paths), start_index + int(limit)
    )
    indices = list(range(start_index, end_index))
    progress = st.progress(0, text="正式测试运行中……")
    status = st.empty()

    for position, query_index in enumerate(indices):
        true_label = str(test_labels[query_index])
        # 测试查询由测试图片的真实类别生成；查询图本身不加入图库
        query = true_label

        top5 = retrieve_top5(
            query, processor, model,
            gallery_features, gallery_paths, gallery_labels
        )
        adaptive, threshold = select_adaptive(top5, ratio)

        for scheme, candidates in (
            ("fixed_top5", top5),
            ("adaptive", adaptive)
        ):
            key = (query_index, scheme)
            if key in completed:
                continue

            try:
                ranked, reason, usage = qwen_rerank(query, candidates)
                first_label = ranked[0]["label"] if ranked else ""
                correct = bool(first_label == true_label)

                row = {
                    "query_index": int(query_index),
                    "query": query,
                    "true_label": true_label,
                    "scheme": scheme,
                    "input_image_count": len(candidates),
                    "qwen_first_label": first_label,
                    "correct": correct,
                    "selected_count": len(ranked),
                    "clip_top1_label": top5[0]["label"] if top5 else "",
                    "adaptive_threshold": float(threshold),
                    "adaptive_ratio": float(ratio),
                    "qwen_reason": reason,
                    "prompt_tokens": getattr(usage, "prompt_tokens", None),
                    "completion_tokens": getattr(usage, "completion_tokens", None),
                    "error": ""
                }
            except Exception as e:
                row = {
                    "query_index": int(query_index),
                    "query": query,
                    "true_label": true_label,
                    "scheme": scheme,
                    "input_image_count": len(candidates),
                    "qwen_first_label": "",
                    "correct": False,
                    "selected_count": 0,
                    "clip_top1_label": top5[0]["label"] if top5 else "",
                    "adaptive_threshold": float(threshold),
                    "adaptive_ratio": float(ratio),
                    "qwen_reason": "",
                    "prompt_tokens": None,
                    "completion_tokens": None,
                    "error": f"{type(e).__name__}: {e}"
                }

            append_record(row)
            completed[key] = row
            # 轻微间隔，避免连续请求过快
            time.sleep(0.15)

        progress.progress(
            (position + 1) / max(1, len(indices)),
            text=f"已处理 {position + 1}/{len(indices)} 个测试查询"
        )
        status.write(
            f"当前查询：{query_index + 1}/{len(test_paths)}；"
            f"已记录 {len(completed)} 条方案结果。"
        )

    return export_records_to_csv()


def calculate_metrics(df):
    metrics = []
    for scheme, label in (
        ("fixed_top5", "固定 Top-5"),
        ("adaptive", "自适应候选")
    ):
        subset = df[df["scheme"] == scheme].copy()
        if subset.empty:
            continue

        # 只将成功完成Qwen调用的记录纳入准确率分母；
        # 失败记录单独报告，避免把API故障伪装成模型判断。
        successful = subset[subset["error"].fillna("") == ""]
        total = len(successful)
        accuracy = (
            float(successful["correct"].astype(bool).mean())
            if total else 0.0
        )
        avg_n = (
            float(successful["input_image_count"].mean())
            if total else 0.0
        )
        metrics.append({
            "方案": label,
            "成功完成查询数": total,
            "API失败数": len(subset) - total,
            "正确查询数": int(successful["correct"].astype(bool).sum()) if total else 0,
            "准确率 a": accuracy,
            "平均输入图片数 n": avg_n
        })
    return pd.DataFrame(metrics)


# =========================================================
# 7. 页面
# =========================================================
st.title("🔍 CLIP 自适应图像检索系统")
st.caption("Chinese-CLIP 初步检索 + 通义千问视觉重排 + 固定Top-5/自适应实验")

with st.spinner("正在加载 Chinese-CLIP 和 Caltech-101 特征数据……"):
    try:
        processor, clip_model = load_clip_model()
        gallery, tune, test = load_all_data()
    except Exception as e:
        st.error(f"系统加载失败：{type(e).__name__}: {e}")
        st.stop()

gallery_features, gallery_paths, gallery_labels = gallery
_, tune_paths, tune_labels = tune
_, test_paths, test_labels = test

st.success(
    f"系统加载成功：Gallery {len(gallery_paths)}张，"
    f"Tune {len(tune_paths)}张，Test {len(test_paths)}张；设备：{DEVICE}"
)

tab_search, tab_experiment, tab_results = st.tabs(
    ["单次检索", "两种方案实验", "实验结果"]
)

# ------------------------- 单次检索 -------------------------
with tab_search:
    st.subheader("中文文本检索")
    query = st.text_input(
        "输入检索内容",
        placeholder="例如：一只狗、飞机、摩托车"
    )
    search_mode = st.radio(
        "选择检索方案",
        ["固定 Top-5", "自适应候选"],
        horizontal=True
    )
    run_search = st.button("开始检索", type="primary", key="single_search")

    if run_search:
        if not query.strip():
            st.warning("请先输入检索内容")
        else:
            top5 = retrieve_top5(
                query.strip(), processor, clip_model,
                gallery_features, gallery_paths, gallery_labels
            )
            ratio = 0.015
            if TUNE_RESULT_PATH.exists():
                with open(TUNE_RESULT_PATH, "r", encoding="utf-8") as f:
                    ratio = float(json.load(f).get("selected_ratio", ratio))

            adaptive, threshold = select_adaptive(top5, ratio)
            candidates = top5 if search_mode == "固定 Top-5" else adaptive

            st.write(f"CLIP Top-5 检索结果（图库共 {len(gallery_paths)} 张）")
            st.dataframe(pd.DataFrame(top5)[["rank", "label", "similarity"]])
            st.write(f"本次送入通义千问：{len(candidates)}张")
            st.caption(f"自适应阈值比例={ratio:.4f}，阈值差={threshold:.5f}")

            for item in candidates:
                p = Path(item["path"])
                if not p.is_absolute():
                    p = PROJECT_DIR / p
                cols = st.columns([1, 3])
                with cols[0]:
                    st.image(str(p), use_container_width=True)
                with cols[1]:
                    st.write(
                        f"类别：{item['label']} | "
                        f"相似度：{item['similarity']:.4f}"
                    )

            if st.button("将本次候选图片发送给通义千问", key="send_qwen"):
                with st.spinner("通义千问正在分析候选图片……"):
                    ranked, reason, usage = qwen_rerank(query.strip(), candidates)
                st.write("大模型排序结果：")
                for rank, item in enumerate(ranked, start=1):
                    st.write(f"{rank}. {item['label']}（CLIP相似度 {item['similarity']:.4f}）")
                st.info(reason)
                if usage:
                    st.caption(
                        f"Prompt tokens: {usage.prompt_tokens}；"
                        f"Completion tokens: {usage.completion_tokens}"
                    )

# ------------------------- Tune 调参 -------------------------
with tab_experiment:
    st.subheader("第一步：使用100张 Tune 数据调整自适应参数")
    st.write(
        "程序会尝试多个阈值比例，优先选择 Tune 集中候选图片包含正确类别比例较高、"
        "同时平均候选数量较少的参数。该步骤只调用本地 CLIP，不调用 Qwen。"
    )
    ratios = st.multiselect(
        "候选阈值比例",
        options=[0.005, 0.01, 0.015, 0.02, 0.03, 0.05],
        default=[0.005, 0.01, 0.015, 0.02, 0.03]
    )

    if st.button("运行 Tune 参数调整", type="primary"):
        if not ratios:
            st.warning("至少选择一个阈值比例")
        else:
            with st.spinner("正在使用100张Tune图片进行本地参数调整……"):
                calibration = calibrate_with_tune(
                    processor, clip_model, gallery, tune, ratios
                )
            st.success(
                f"参数调整完成！选定阈值比例：{calibration['selected_ratio']}"
            )
            st.dataframe(pd.DataFrame(calibration["tune_summary"]))

    st.divider()
    st.subheader("第二步：在300张 Test 数据上比较两种方案")
    st.warning(
        "正式实验最多需要600次Qwen请求（300个查询×2种方案），会消耗API额度或产生费用。"
        "建议先用少量查询试跑，确认无误后再跑完整300张。"
    )

    if TUNE_RESULT_PATH.exists():
        with open(TUNE_RESULT_PATH, "r", encoding="utf-8") as f:
            calibration = json.load(f)
        selected_ratio = float(calibration["selected_ratio"])
        st.success(f"当前已调整阈值比例：{selected_ratio:.4f}")
    else:
        selected_ratio = 0.015
        st.info("尚未运行Tune调参，当前暂用默认比例0.015。建议先完成上面的Tune调参。")

    test_limit = st.selectbox(
        "本次测试查询数量",
        options=[5, 10, 20, 50, 300],
        index=0,
        help="先选择5或10进行试跑；确认API与结果文件正常后，再选择300完成正式实验。"
    )

    if st.button("开始两种方案测试", type="primary"):
        with st.spinner("正在执行固定Top-5与自适应方案……"):
            df = run_test_experiment(
                processor, clip_model, gallery, test,
                selected_ratio, start_index=0, limit=test_limit
            )
        st.success("本轮测试处理结束。已完成的记录会保存，可再次运行续做。")
        if df is not None:
            st.dataframe(calculate_metrics(df), use_container_width=True)

    st.caption(
        "断点续跑：结果保存在 experiment_results/experiment_progress.jsonl。"
        "重复点击会跳过已完成的查询与方案，不会重复调用已记录的项目。"
    )

# ------------------------- 实验结果 -------------------------
with tab_results:
    st.subheader("实验结果统计")
    df = export_records_to_csv()
    if df is None or df.empty:
        st.info("目前还没有实验记录。请先运行Tune调参和Test测试。")
    else:
        metrics = calculate_metrics(df)
        st.dataframe(metrics, use_container_width=True)

        st.write("逐条实验记录")
        st.dataframe(df, use_container_width=True)

        st.download_button(
            "下载实验明细 CSV",
            data=EXPERIMENT_CSV.read_bytes(),
            file_name="caltech101_experiment_results.csv",
            mime="text/csv"
        )

        # 综合得分按用户指定公式计算；k可在此处调整
        k = st.slider("综合得分权重 k", min_value=0.1, max_value=0.9, value=0.7, step=0.05)
        if not metrics.empty:
            score_rows = []
            for _, row in metrics.iterrows():
                a = float(row["准确率 a"])
                n = float(row["平均输入图片数 n"])
                score = k * a + (1 - k) * ((5 - n) / 4)
                score_rows.append({
                    "方案": row["方案"],
                    "准确率 a": a,
                    "平均输入图片数 n": n,
                    "综合得分": score
                })
            st.write("综合得分")
            st.dataframe(pd.DataFrame(score_rows), use_container_width=True)

        st.caption(
            "准确率定义：Qwen最终排序第一张图片的真实类别与查询类别一致，"
            "正确查询数/成功完成Qwen调用的查询数。API失败单独统计。"
        )

with st.expander("系统信息"):
    st.write(f"Chinese-CLIP模型目录：{MODEL_PATH}")
    st.write(f"图库特征：{GALLERY_FEATURE_PATH.name}")
    st.write(f"运行设备：{DEVICE}")
    st.write(f"Qwen模型：{QWEN_MODEL}")
    st.write("每次发送给Qwen的图片数量均限制为不超过5张。")

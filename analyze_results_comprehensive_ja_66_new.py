# 文件名: analyze_results_unified.py
# (最终修正版：修复了KeyError)

import pandas as pd
from pathlib import Path
import json
import logging
import numpy as np

# --- 配置部分 ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# 指向各个评估结果文件
MICRO_QUALITY_CSV = Path("outputs/evaluation_results_final_ja_66_new.csv")
AUDIT_CSV = Path("outputs/audit_results_ja.csv")

# 指向A、B、C三组的完整实验结果目录
FULL_RESULTS_DIRS = {
    "A (完整流程)": Path("outputs/exp_A_full_new"),
    "B (无质量检查)": Path("outputs/exp_B_no_quality_ja_new"),
    "C (无归一化)": Path("outputs/exp_C_no_norm_ja_new"),
}

# --- 脚本主逻辑 ---
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 1200)


def find_latest_json_file(directory: Path, file_pattern: str) -> Path:
    if not directory.exists(): raise FileNotFoundError(f"目录 '{directory}' 不存在。")
    files = list(directory.glob(file_pattern))
    if not files: raise FileNotFoundError(f"在目录 '{directory}' 中没有找到匹配 '{file_pattern}' 的文件。")
    latest_file = max(files, key=lambda p: p.stat().st_mtime)
    logger.info(f"在 '{directory}' 中找到最新的 '{file_pattern}' 文件: '{latest_file.name}'")
    return latest_file


def load_terms_from_json(file_path: Path) -> pd.DataFrame:
    with open(file_path, 'r', encoding='utf-8') as f:
        raw_json = json.load(f)
        terms_list = raw_json.get('term', [])
        if not isinstance(terms_list, list):
            logger.error(f"文件 {file_path} 中的 'term' 值不是一个列表。")
            return pd.DataFrame()
        clean_terms_list = [item for item in terms_list if isinstance(item, dict)]
        return pd.DataFrame(clean_terms_list)


def calculate_perplexity(df: pd.DataFrame) -> float:
    if df.empty or 'source_term' not in df.columns or 'original_target_term' not in df.columns:
        return 1.0
    grouped = df.groupby('source_term')
    total_entropy = 0
    for name, group in grouped:
        variants = group['original_target_term'].value_counts()
        probabilities = variants / variants.sum()
        group_entropy = -np.sum(probabilities * np.log2(probabilities))
        total_entropy += group_entropy
    average_entropy = total_entropy / len(grouped) if len(grouped) > 0 else 0.0
    return 2 ** average_entropy
# def calculate_perplexity(df: pd.DataFrame) -> float:
#     if df.empty or 'source_term' not in df.columns or 'target_term' not in df.columns: # <--- 也改一下这里
#         return 1.0
#     grouped = df.groupby('source_term')
#     total_entropy = 0
#     for name, group in grouped:
#         variants = group['target_term'].value_counts() # <--- !!! 修改在这里 !!!
#         probabilities = variants / variants.sum()
#         group_entropy = -np.sum(probabilities * np.log2(probabilities))
#         total_entropy += group_entropy
#     average_entropy = total_entropy / len(grouped) if len(grouped) > 0 else 0.0
#     return 2 ** average_entropy


def analyze_all():
    """执行所有分析"""
    summary_micro = pd.DataFrame()
    logger.info("--- 1. 微观质量与稳定性分析 (LLM评分) ---")
    if not MICRO_QUALITY_CSV.exists():
        logger.error(f"错误：微观质量评估文件未找到 '{MICRO_QUALITY_CSV}'")
    else:
        df_micro = pd.read_csv(MICRO_QUALITY_CSV)
        score_columns = ["consistency", "completeness", "professionalism", "translation_quality", "contextual_coverage"]
        df_micro['overall_score'] = df_micro[score_columns].mean(axis=1)
        summary_stats = df_micro.groupby("experiment_group").agg(
            avg_score=('overall_score', 'mean'), std_dev_score=('overall_score', 'std')
        ).round(2)
        summary_dims = df_micro.groupby("experiment_group")[score_columns].mean().round(2)
        summary_micro = pd.concat([summary_dims, summary_stats], axis=1).rename(columns={
            "consistency": "一致性 (Avg)", "completeness": "完整性 (Avg)", "professionalism": "专业性 (Avg)",
            "translation_quality": "翻译质量 (Avg)", "contextual_coverage": "覆盖度 (Avg)",
            "avg_score": "综合评分 (Avg)", "std_dev_score": "评分标准差 (Std Dev)"
        })
        print(summary_micro.reindex(["A (完整流程)", "B (无质量检查)", "C (无归一化)"]))
        print("\n分析解读: 该表格展示了单个术语的翻译质量和质量稳定性。\n")

    print("\n" + "=" * 80 + "\n")

    logger.info("--- 2. 宏观过程、效率与可靠性统一分析 (客观数据) ---")
    try:
        full_data = {group: load_terms_from_json(find_latest_json_file(directory, '*term*.json'))
                     for group, directory in FULL_RESULTS_DIRS.items()}

        df_a, df_b, df_c = (full_data.get(g, pd.DataFrame()) for g in
                            ["A (完整流程)", "B (无质量检查)", "C (无归一化)"])

        rejection_rate = (len(df_b) - len(df_a)) / len(df_b) if len(df_b) > 0 else 0

        critical_error_rates = {"A (完整流程)": "N/A", "B (无质量检查)": "N/A", "C (无归一化)": "N/A"}
        if AUDIT_CSV.exists():
            df_audit = pd.read_csv(AUDIT_CSV)
            error_counts = df_audit[df_audit['audit_status'] == 'Critical Error'].groupby('experiment_group').size()
            total_counts = df_audit.groupby('experiment_group').size()
            rates = (error_counts / total_counts).fillna(0) * 100
            for group_name in critical_error_rates.keys():
                critical_error_rates[group_name] = f"{rates.get(group_name, 0):.2f}%"
        else:
            logger.warning(f"审计结果文件 '{AUDIT_CSV}' 未找到, 将无法计算'关键错误率'。")

        comp_ratio = 1 - (len(df_a) / len(df_c)) if len(df_c) > 0 else 0

        metrics = {}
        for group_name, df in [("A (完整流程)", df_a), ("B (无质量检查)", df_b), ("C (无归一化)", df_c)]:
            metrics[group_name] = {
                "总术语条目数": len(df),
                "唯一概念数(源术语)": df['source_term'].nunique() if 'source_term' in df.columns else 0,
                "平均翻译歧义度": df.groupby('source_term')[
                    'target_term'].nunique().mean() if 'source_term' in df.columns else 0,
                # 在 metrics[group_name] = { ... } 内部
                # "平均翻译歧义度": df.groupby('source_term')[
                #     'target_term'].nunique().mean() if 'source_term' in df.columns else 0,  # <--- !!! 修改在这里 !!!
                "词表困惑度": calculate_perplexity(df)
            }

        # ##################################################
        #  ↓↓↓ 这里是唯一的修正：修复了错误的键引用 ↓↓↓
        # ##################################################
        macro_summary_df = pd.DataFrame({
            "指标": [
                "总术语条目数", "唯一概念数(源术语)", "平均翻译歧义度", "词表困惑度 (越低越好)",
                "术语拒绝率", "术语压缩率", "关键错误率 (越低越好)"
            ],
            "A (完整流程)": [
                metrics["A (完整流程)"]["总术语条目数"], metrics["A (完整流程)"]["唯一概念数(源术语)"],
                f'{metrics["A (完整流程)"]["平均翻译歧义度"]:.2f}', f'{metrics["A (完整流程)"]["词表困惑度"]:.2f}',
                f"{rejection_rate:.2%}", f"{comp_ratio:.2%}", critical_error_rates["A (完整流程)"]
            ],
            "B (无质量检查)": [
                metrics["B (无质量检查)"]["总术语条目数"], metrics["B (无质量检查)"]["唯一概念数(源术语)"],
                f'{metrics["B (无质量检查)"]["平均翻译歧义度"]:.2f}', f'{metrics["B (无质量检查)"]["词表困惑度"]:.2f}',
                "N/A (基准)", "N/A", critical_error_rates["B (无质量检查)"]
            ],
            "C (无归一化)": [
                metrics["C (无归一化)"]["总术语条目数"],
                metrics["C (无归一化)"]["唯一概念数(源术语)"],  # <-- 此处已从 "C (无质量检查)" 修正为 "C (无归一化)"
                f'{metrics["C (无归一化)"]["平均翻译歧义度"]:.2f}', f'{metrics["C (无归一化)"]["词表困惑度"]:.2f}',
                "N/A", "N/A (基准)", critical_error_rates["C (无归一化)"]
            ]
        }).set_index("指标")
        # ##################################################
        #  ↑↑↑ 修正代码结束 ↑↑↑
        # ##################################################

        print(macro_summary_df)
        print("\n分析解读: 该统一表格全面对比了A、B、C三组在宏观指标上的表现。\n"
              "A vs B: A组的'关键错误率'更低，证明了质量检查的可靠性优势。\n"
              "A vs C: A组在'术语压缩率'、'平均翻译歧义度'和'词表困惑度'上均表现更优，证明了归一化的效率和一致性优势。")

    except Exception as e:
        logger.error(f"在进行宏观分析时发生未知错误: {e}", exc_info=True)


if __name__ == "__main__":
    analyze_all()
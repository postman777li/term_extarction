import os
import json
import random
import logging
from pathlib import Path

# 配置日志记录
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# --- 配置部分 ---

# 定义三个实验的输入和输出
EXPERIMENTS = {
    "A": {
        "input_dir": Path("outputs/exp_A_full_ja"),
        "output_file": Path("outputs/samples_A_ja_large.json"),
        "description": "完整流程"
    },
    "B": {
        "input_dir": Path("outputs/exp_B_no_quality_ja"),
        "output_file": Path("outputs/samples_B_ja_large.json"),
        "description": "去掉 Stage 2 (质量检查)"
    },
    "C": {
        "input_dir": Path("outputs/exp_C_no_norm_ja"),
        "output_file": Path("outputs/samples_C_ja_large.json"),
        "description": "去掉 Stage 3 (归一化)"
    }
}

# 采样数量
SAMPLE_SIZE = 300


# --- 脚本主逻辑 ---

def find_latest_json_file(directory: Path) -> Path:
    """在目录中查找最新的JSON文件。这是为了处理文件名可能包含时间戳的情况。"""
    json_files = list(directory.glob('*.json'))
    if not json_files:
        raise FileNotFoundError(f"在目录 '{directory}' 中没有找到任何JSON文件。")

    # 返回修改时间最新的文件
    latest_file = max(json_files, key=lambda p: p.stat().st_mtime)
    logger.info(f"在 '{directory}' 中找到最新的JSON文件: '{latest_file.name}'")
    return latest_file


def sample_terms(input_file: Path, output_file: Path, sample_size: int, experiment_desc: str):
    """
    从输入的JSON文件中加载术语，随机采样，并保存到输出文件。
    """
    logger.info(f"开始处理实验: {experiment_desc}")

    # 检查输入文件是否存在
    if not input_file.exists():
        logger.error(f"输入文件不存在: {input_file}")
        return

    # 读取JSON文件
    try:
        with open(input_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except json.JSONDecodeError:
        logger.error(f"无法解析JSON文件: {input_file}")
        return
    except Exception as e:
        logger.error(f"读取文件时发生错误 {input_file}: {e}")
        return

    # 提取术语列表，根据你代码的输出格式，术语应该在 'term' 键下
    if 'term' not in data or not isinstance(data['term'], list):
        logger.error(f"文件中缺少 'term' 列表或格式不正确: {input_file}")
        return

    terms = data['term']
    total_terms = len(terms)
    logger.info(f"成功加载 {total_terms} 条术语。")

    # 检查术语数量是否足够
    if total_terms < sample_size:
        logger.warning(
            f"术语总数 ({total_terms}) 少于期望的采样数 ({sample_size})。"
            f"将使用所有 {total_terms} 条术语。"
        )
        sampled_terms = terms
    else:
        # 随机采样
        random.seed(42)  # 使用固定的随机种子确保每次采样结果一致，便于复现
        sampled_terms = random.sample(terms, sample_size)
        logger.info(f"已随机抽取 {len(sampled_terms)} 条术语。")

    # 确保输出目录存在
    output_file.parent.mkdir(parents=True, exist_ok=True)

    # 准备输出数据
    output_data = {
        "metadata": {
            "source_experiment": experiment_desc,
            "source_file": str(input_file),
            "sample_size": len(sampled_terms),
            "total_terms_in_source": total_terms,
            "random_seed": 42
        },
        "sampled_terms": sampled_terms
    }

    # 将采样结果写入新的JSON文件
    try:
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, ensure_ascii=False, indent=2)
        logger.info(f"采样结果已成功保存到: {output_file}")
    except Exception as e:
        logger.error(f"保存文件时发生错误 {output_file}: {e}")


def main():
    """
    主函数，遍历所有实验并执行采样。
    """
    logger.info("--- 开始进行术语采样以供LLM评估 ---")

    for key, config in EXPERIMENTS.items():
        try:
            # 自动查找实验输出目录中最新的JSON文件
            input_file = find_latest_json_file(config["input_dir"])
            sample_terms(input_file, config["output_file"], SAMPLE_SIZE, config["description"])
        except FileNotFoundError as e:
            logger.error(e)
            continue
        except Exception as e:
            logger.error(f"处理实验 '{config['description']}' 时发生未知错误: {e}")
            continue
        print("-" * 30)

    logger.info("--- 所有采样任务已完成 ---")


if __name__ == "__main__":
    main()
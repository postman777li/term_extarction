# 文件名: run_evaluation_final_ja.py

import os
import json
import csv
import time
import logging
import argparse
from pathlib import Path
from openai import AsyncOpenAI, RateLimitError
import asyncio
from tqdm.asyncio import tqdm
from dotenv import load_dotenv
import re

# --- 配置部分 ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# 输入文件 (抽样后的JSON)
INPUT_FILES = {
    "A (完整流程)": Path("outputs/samples_A_ja_large.json"),
    "B (无质量检查)": Path("outputs/samples_B_ja_large.json"),
    "C (无归一化)": Path("outputs/samples_C_ja_large.json"),
}

# 并发控制
MAX_CONCURRENT_REQUESTS = 5

# --- 智能评估 Prompt (与你的run_evaluation1.py完全一致) ---
EVALUATION_PROMPT_TEMPLATE = """
You are a senior legal terminology expert and linguist, fluent in Chinese and **Japanese**, tasked with evaluating a bilingual legal term entry.

Your goal is to assess the overall quality of the term mapping, considering both its accuracy in the original context AND the quality of its final standardized form.

## Evaluation Dimensions & Criteria:

1.  **Consistency (一致性) - Score 1-5:**
    -   Evaluate the consistency of the **original term** (`original_target_term` or `target_term`) with its context.
    -   If a standardized `target_term` is different, assess if the standardization (e.g., singular/plural forms) is logical and consistent with linguistic norms. A good standardization should score high.

2.  **Completeness (完整性) - Score 1-5:**
    -   Does the entry provide rich and relevant context (`source_context`, `target_context`)?
    -   Does the context effectively illustrate the term's usage?

3.  **Professionalism (专业性) - Score 1-5:**
    -   Is the terminology accurate for the specified legal domain?
    -   Does the translation use authoritative, correct legal language?

4.  **Translation Quality (翻译质量) - Score 1-5:**
    -   Evaluate the translation quality of the **original term** (`original_target_term` or `target_term`) against the `source_term`.
    -   Is the translation fluent, natural, and idiomatic? It should avoid being overly literal.

5.  **Contextual Coverage (覆盖度) - Score 1-5:**
    -   Does the provided context snippet adequately cover the term's usage?
    -   Is the chosen context a high-quality example that helps a user understand the term?

## Input Term:
The term entry you need to evaluate is:
{term_json}

## Your Task:
1.  First, focus on the **original term** (found in `original_target_term` if it exists, otherwise use `target_term`) and its context to judge the core translation quality and relevance.
2.  If the final `target_term` is different from the original (i.e., it has been standardized), you should **REWARD** this as a positive feature for consistency, provided the standardization is correct (e.g., 'contracts' -> 'contract/contracts'). Do not penalize it for not matching the context verbatim.
3.  Your output MUST be a single, valid JSON object with your scores.

## Output Format Example:
{{
  "consistency": 4.8,
  "completeness": 4.0,
  "professionalism": 5.0,
  "translation_quality": 4.7,
  "contextual_coverage": 4.2
}}
"""


async def evaluate_term_with_llm(client, term_data, semaphore, model_name):
    """使用LLM评估单个术语 (增加了对不规范JSON输出的鲁棒性处理)"""
    async with semaphore:
        # 准备用于评估的JSON对象
        term_to_evaluate = term_data

        prompt = EVALUATION_PROMPT_TEMPLATE.format(term_json=json.dumps(term_to_evaluate, ensure_ascii=False, indent=2))
        max_retries = 3
        for attempt in range(max_retries):
            try:
                response = await client.chat.completions.create(
                    model=model_name,
                    messages=[{"role": "user", "content": prompt}],
                    response_format={"type": "json_object"},
                    temperature=0.1,
                )
                scores_json_raw = response.choices[0].message.content
                if not scores_json_raw:
                    raise json.JSONDecodeError("LLM returned an empty string.", scores_json_raw, 0)

                match = re.search(r'```json\s*(\{.*?\})\s*```', scores_json_raw, re.DOTALL)
                if match:
                    scores_json = match.group(1)
                else:
                    scores_json = scores_json_raw.strip()

                try:
                    start_index = scores_json.index('{')
                    end_index = scores_json.rindex('}') + 1
                    scores_json = scores_json[start_index:end_index]
                except ValueError:
                    raise json.JSONDecodeError("Valid JSON object not found in the response.", scores_json_raw, 0)

                scores = json.loads(scores_json)

                # 增加鲁棒性检查，处理可能出现的嵌套输出
                if len(scores) == 1 and isinstance(list(scores.values())[0], dict):
                    nested_scores = list(scores.values())[0]
                    if all(key in nested_scores for key in ["consistency", "completeness"]):
                        return nested_scores

                return scores

            except (RateLimitError, asyncio.TimeoutError):
                wait_time = (2 ** attempt)
                logger.warning(f"Rate limit or timeout. Retrying in {wait_time} seconds...")
                await asyncio.sleep(wait_time)
            except json.JSONDecodeError as e:
                logger.error(
                    f"Error decoding JSON for term '{term_data.get('source_term')}': {e}. Attempt {attempt + 1}/{max_retries}")
                if attempt == max_retries - 1: return None
                await asyncio.sleep(1)
            except Exception as e:
                logger.error(f"An unexpected error occurred: {e}. Attempt {attempt + 1}/{max_retries}")
                if attempt == max_retries - 1: return None
                await asyncio.sleep(1)
        return None


async def main(args):
    """主函数"""
    load_dotenv()
    client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"), base_url=os.getenv("OPENAI_BASE_URL"))
    model_name = os.getenv("OPENAI_MODEL", "deepseek-v3-250324")
    logger.info(f"客户端初始化成功，将使用模型: '{model_name}'")

    semaphore = asyncio.Semaphore(MAX_CONCURRENT_REQUESTS)
    output_file = Path(args.output)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    csv_headers = ["experiment_group", "source_term", "target_term",
                   "consistency", "completeness", "professionalism",
                   "translation_quality", "contextual_coverage"]
    with open(output_file, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=csv_headers)
        writer.writeheader()

    logger.info("--- 开始执行最终版智能评估流程 (保持5个原始指标) ---")

    tasks = []
    all_terms_data = []
    for group_name, file_path in INPUT_FILES.items():
        if not file_path.exists():
            logger.error(f"输入文件未找到: {file_path}")
            continue
        with open(file_path, 'r', encoding='utf-8') as f:
            terms = json.load(f).get("sampled_terms", [])
            for term in terms:
                all_terms_data.append((group_name, term))
                tasks.append(evaluate_term_with_llm(client, term, semaphore, model_name))

    results_to_write = []
    results = await tqdm.gather(*tasks, desc="正在进行智能评估")

    for i, scores in enumerate(results):
        group_name, term = all_terms_data[i]
        if scores and all(k in scores for k in csv_headers[3:]):
            result_row = {"experiment_group": group_name, "source_term": term.get("source_term"),
                          "target_term": term.get("target_term"), **scores}
            results_to_write.append(result_row)
        else:
            logger.error(f"未能评估或评估结果格式不完整: {term.get('source_term')}, 得到的分数: {scores}")

    if results_to_write:
        with open(output_file, 'a', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=csv_headers)
            writer.writerows(results_to_write)

    logger.info(f"--- 评估完成！结果已保存到 {output_file} ---")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LLM-as-a-Judge 自动化术语评估 (最终版)")
    parser.add_argument('-o', '--output', type=str, default='outputs/evaluation_results_final_ja_66_large.csv',
                        help='指定输出的CSV文件名')
    args = parser.parse_args()
    asyncio.run(main(args))
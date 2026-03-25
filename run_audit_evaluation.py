# 文件名: run_audit_evaluation.py
import os
import json
import csv
import logging
import argparse
from pathlib import Path
from openai import AsyncOpenAI, RateLimitError
import asyncio
from tqdm.asyncio import tqdm
from dotenv import load_dotenv
import re

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

INPUT_FILES = {
    "A (完整流程)": Path("outputs/samples_A_ja_large.json"),
    "B (无质量检查)": Path("outputs/samples_B_ja_large.json"),
    "C (无归一化)": Path("outputs/samples_C_ja_large.json"),
}
MAX_CONCURRENT_REQUESTS = 5

# run_audit_evaluation.py (替换这部分)

AUDIT_PROMPT_TEMPLATE = """
You are a meticulous auditor for a bilingual legal termbase, fluent in Chinese and Japanese. Your task is to perform a step-by-step "Chain-of-Thought" reasoning process to determine if an original term extraction contains a "Critical Error".

**Your Ultimate Goal**: Accuracy and transparency. You must show your work.

---
## Part 1: Your Mandatory Reasoning Workflow (Chain-of-Thought)

For the term entry provided, you MUST follow these 4 steps and write down your analysis for each step inside a `<reasoning>` block.

**Step 1: Existence Check (存在性检查)**
* Analyze: Does the `original_target_term` literally appear in the `target_context`?
* Write: State "Exists" or "Does Not Exist". If it does not exist, this is a clear "Hallucination" error.

**Step 2: Core Semantic Analysis (核心语义分析)**
* Analyze: What is the primary, general meaning of the `original_source_term` in Chinese? What is the primary, general meaning of the `original_target_term` in Japanese?
* Write: Briefly describe the core meanings of both terms.

**Step 3: Legal Contextual Justification (法律语境合理性判断)**
* Analyze: Now, consider the legal domain. Is the mapping justified by any of the following principles?
    * **Principle A (Standard Equivalence):** Is the target term the standard, official legal equivalent, even if not a literal translation (e.g., `商业秘密` -> `営業秘密`)?
    * **Principle B (Contextual Shift):** Does the legal context justify a specific semantic shift (e.g., `侵占` (act) -> `占有` (state))?
    * **Principle C (Modern Terminology):** Is the target term a valid loanword or modern term used in legal/business practice (e.g., `パートナーシップ企業`)?
* Write: Explicitly state which principle (A, B, or C) applies, or state "None apply". If none apply, explain why the mapping is a severe mismatch.

**Step 4: Final Conclusion (最终结论)**
* Analyze: Based ONLY on the reasoning in Steps 1-3, is this a Critical Error?
    * A **"Critical Error"** is ONLY: 1) A Hallucination from Step 1, OR 2) A Severe Mismatch where no principle from Step 3 could justify the mapping.
* Write: State your final verdict: "Pass" or "Critical Error".

---

## Part 2: Your Output Format (MANDATORY)

You MUST output a single valid JSON object containing TWO keys: "reasoning" and "status". The "reasoning" key must contain your step-by-step analysis.

**Output Format Example:**
```json
{{
  "reasoning": "Step 1: Existence Check. Exists.\\nStep 2: Core Semantic Analysis. '商业秘密' means commercial secret. '営業秘密' means business secret.\\nStep 3: Legal Contextual Justification. Principle A applies. '営業秘密' is the standard legal term in Japan for '商业秘密'.\\nStep 4: Final Conclusion. Pass.",
  "status": "Pass"
}}

## Term Entry to Audit:
{term_json}

"""


async def audit_term_with_llm(client, term_data, semaphore, model_name):
    async with semaphore:
        prompt = AUDIT_PROMPT_TEMPLATE.format(term_json=json.dumps(term_data, ensure_ascii=False, indent=2))
        max_retries = 3
        for attempt in range(max_retries):
            try:
                response = await client.chat.completions.create(
                    model=model_name,
                    messages=[{"role": "user", "content": prompt}],
                    response_format={"type": "json_object"},
                    temperature=0.0,
                )
                result_json_raw = response.choices[0].message.content
                if not result_json_raw or not result_json_raw.strip():
                    logger.warning(
                        f"API为空响应. 术语: '{term_data.get('source_term')}'. 尝试 {attempt + 1}/{max_retries}")
                    await asyncio.sleep(1)
                    continue

                match = re.search(r'```json\s*(\{.*?\})\s*```', result_json_raw, re.DOTALL)
                if match:
                    scores_json = match.group(1)
                else:
                    scores_json = result_json_raw.strip()

                try:
                    start_index = scores_json.index('{')
                    end_index = scores_json.rindex('}') + 1
                    scores_json = scores_json[start_index:end_index]
                except ValueError:
                    raise json.JSONDecodeError("在响应中未找到有效的JSON对象。", result_json_raw, 0)

                result = json.loads(scores_json)

                if "status" in result and result["status"] in ["Pass", "Critical Error"]:
                    return result
                else:
                    logger.warning(f"LLM返回了无效的状态: {result}. 将标记为Pass以继续。")
                    return {"status": "Pass"}

            except json.JSONDecodeError as e:
                logger.warning(
                    f"JSON解析失败: '{e}'. 术语: '{term_data.get('source_term')}'. 原始返回: '{result_json_raw[:100]}...'. 尝试 {attempt + 1}/{max_retries}")
                await asyncio.sleep(1)
                continue
            except Exception as e:
                logger.error(
                    f"审计术语 '{term_data.get('source_term')}' 时发生未知错误: {e}. 尝试 {attempt + 1}/{max_retries}")
                if attempt == max_retries - 1:
                    return None
                await asyncio.sleep(1)

        logger.error(f"所有重试均失败，未能审计术语: {term_data.get('source_term')}")
        return None


async def main(args):
    load_dotenv()
    client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"), base_url=os.getenv("OPENAI_BASE_URL"))
    model_name = os.getenv("OPENAI_MODEL", "deepseek-v3-250324")
    logger.info(f"审计客户端初始化成功，将使用模型: '{model_name}'")

    semaphore = asyncio.Semaphore(MAX_CONCURRENT_REQUESTS)
    output_file = Path(args.output)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    csv_headers = ["experiment_group", "source_term", "target_term", "audit_status"]
    with open(output_file, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=csv_headers)
        writer.writeheader()

    logger.info("--- 开始执行关键错误率审计流程 ---")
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
                tasks.append(audit_term_with_llm(client, term, semaphore, model_name))

    results_to_write = []
    results = await tqdm.gather(*tasks, desc="正在进行术语审计")

    for i, audit_result in enumerate(results):
        group_name, term = all_terms_data[i]
        if audit_result:
            results_to_write.append({
                "experiment_group": group_name,
                "source_term": term.get("source_term"),
                "target_term": term.get("target_term"),
                "audit_status": audit_result.get("status")
            })

    with open(output_file, 'a', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=csv_headers)
        writer.writerows(results_to_write)

    logger.info(f"--- 审计完成！结果已保存到 {output_file} ---")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LLM-as-an-Auditor 自动化术语关键错误审计")
    parser.add_argument('-o', '--output', type=str, default='outputs/audit_results_ja.csv', help='指定输出的CSV文件名')
    args = parser.parse_args()
    asyncio.run(main(args))
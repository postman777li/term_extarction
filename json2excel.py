import json
import pandas as pd

# 1. 设置文件名
INPUT_JSON = 'extracted_output.json'  # 你上传的这个文件名
OUTPUT_EXCEL = 'final_terms.xlsx'  # 你想生成的 Excel 文件名

try:
    print(f"正在读取 {INPUT_JSON} ...")
    with open(INPUT_JSON, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # 2. 提取术语列表
    terms = data.get('term', [])
    print(f"发现 {len(terms)} 条术语数据，正在转换...")

    if terms:
        # 3. 转换为 DataFrame
        df = pd.DataFrame(terms)

        # 4. 挑选和排序你需要的列（让表格更清晰）
        # 这里我根据你文件里的字段做了优化
        columns_order = [
            'source_term', 'target_term',  # 术语对
            'confidence', 'category',  # 置信度和类别
            'law', 'domain', 'year',  # 法律来源信息
            'source_context', 'target_context'  # 上下文例句
        ]
        # 自动处理列是否存在，防止报错
        existing_cols = [c for c in columns_order if c in df.columns]
        other_cols = [c for c in df.columns if c not in existing_cols]
        df = df[existing_cols + other_cols]

        # 5. 保存为 Excel
        df.to_excel(OUTPUT_EXCEL, index=False)
        print(f"✅ 成功！表格已生成：{OUTPUT_EXCEL}")
    else:
        print("⚠️ 文件中没有术语数据。")

except Exception as e:
    print(f"❌ 发生错误: {e}")
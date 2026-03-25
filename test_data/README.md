# Test Data - 测试数据 - テストデータ

## Overview / 概述 / 概要

This directory contains sample bilingual sentence pairs for testing the term extraction tool.

本目录包含用于测试术语提取工具的样本双语句子对。

このディレクトリには、用語抽出ツールをテストするためのサンプルバイリンガル文ペアが含まれています。

## Files / 文件 / ファイル

### 1. `sample_zh_en_100.json` - Chinese-English Pairs / 中英对照 / 中英対訳

- **Size / 大小 / サイズ**: 100 sentence pairs
- **Source Languages / 源语言 / ソース言語**: Chinese (Simplified)
- **Target Language / 目标语言 / ターゲット言語**: English
- **Domains / 领域 / ドメイン**:
  - Personal Information Protection Law (个人信息保护法)
  - Technology Law (科学技术进步法)
  - Data Security Law (数据安全法)
  - Labor Dispute Mediation and Arbitration Law (劳动争议调解仲裁法)
  - Tort Law (侵权责任法)

### 2. `sample_zh_ja_100.json` - Chinese-Japanese Pairs / 中日对照 / 中日対訳

- **Size / 大小 / サイズ**: 100 sentence pairs
- **Source Languages / 源语言 / ソース言語**: Chinese (Simplified)
- **Target Language / 目标语言 / ターゲット言語**: Japanese
- **Domains / 领域 / ドメイン**: Same as above (同上)

## Data Format / 数据格式 / データ形式

**格式与 `train_set_zh_en.json` 完全一致 / Same format as `train_set_zh_en.json` / `train_set_zh_en.json`と同じ形式**

```json
{
  "metadata": {
    "pair": "zh-en",
    "total_entries": 100,
    "domains": ["个人信息保护法", "侵权责任法", ...],
    "seed": 42,
    "sample_from": 412,
    "source_files": ["..."],
    "created_at": "2025-10-07T19:07:05.448525"
  },
  "entries": [
    {
      "law": "侵权责任法",
      "domain": "TortLaw",
      "year": 2010,
      "id": 23,
      "zh": "被侵权人死亡的...",
      "en": "Where a tort causes..."
    }
  ]
}
```

### Field Descriptions / 字段说明 / フィールド説明

- **`zh`**: Chinese text / 中文文本 / 中国語テキスト
- **`en`**: English text / 英文文本 / 英語テキスト  
- **`ja`**: Japanese text / 日文文本 / 日本語テキスト
- **`law`**: Law name / 法律名称 / 法律名
- **`domain`**: Legal domain / 法律领域 / 法律分野
- **`year`**: Enactment year / 颁布年份 / 制定年
- **`id`**: Entry ID / 条目ID / エントリーID

## Usage / 使用方法 / 使用方法

### Run Term Extraction on Test Data / 对测试数据运行术语提取

```bash
# Using simple example / 使用简单示例
python term_extract.py test_data/sample_zh_en_100.json -o outputs --checkpoint outputs/checkpoint.json

# Using concurrent processing / 使用并发处理
python examples/concurrent_bilingual_term_extract_v2.py \
    --input test_data/sample_zh_en_100.json \
    --output outputs/ \
    --max-workers 3
```

### Load Data in Python / 在Python中加载数据

```python
import json

# Load Chinese-English pairs
with open('test_data/sample_zh_en_100.json', 'r', encoding='utf-8') as f:
    zh_en_data = json.load(f)

print(f"Loaded {zh_en_data['metadata']['total_entries']} sentence pairs")
print(f"Language pair: {zh_en_data['metadata']['pair']}")
print(f"Domains: {', '.join(zh_en_data['metadata']['domains'])}")

# Extract a single pair for testing
sample_pair = zh_en_data['entries'][0]
source_text = sample_pair['zh']  # Chinese text
target_text = sample_pair['en']  # English text

print(f"\nSample:")
print(f"ZH: {source_text[:50]}...")
print(f"EN: {target_text[:50]}...")
```

## Statistics / 统计信息 / 統計情報

### Chinese-English (中英)

- Total pairs: **100**
- Average source length: ~120 characters
- Average target length: ~200 characters
- Laws covered: **5 different laws**

### Chinese-Japanese (中日)

- Total pairs: **100**
- Average source length: ~120 characters
- Average target length: ~150 characters
- Laws covered: **5 different laws**

## Sample Data / 样本数据 / サンプルデータ

### Example 1 - Personal Information Protection / 个人信息保护 / 個人情報保護

**Chinese**: 个人信息处理者应当对其个人信息处理活动负责，并采取必要措施保障所处理的个人信息的安全。

**English**: Personal information processors shall be responsible for their personal information processing activities and take necessary measures to ensure the security of the personal information they process.

**Japanese**: 個人情報取扱事業者は、自らの個人情報処理活動に責任を負い、処理する個人情報の安全を保障するために必要な措置を講じなければならない。

### Example 2 - Tort Law / 侵权责任法 / 不法行為法

**Chinese**: 被侵权人死亡的，其近亲属有权请求侵权人承担侵权责任。

**English**: Where a tort causes the death to the victim, the close relative of the victim shall be entitled to require the tortfeasor to assume the tort liability.

**Japanese**: 被害者が死亡した場合、その近親者は加害者に不法行為責任を負うよう請求する権利を有する。

## Notes / 注意事项 / 注意事項

1. **Randomization / 随机化 / ランダム化**: Data is randomly sampled with seed=42 for reproducibility
2. **Quality / 质量 / 品質**: All pairs are from official legal translations
3. **Diversity / 多样性 / 多様性**: Covers multiple legal domains and years
4. **Real-world / 真实性 / 実世界性**: Authentic legal texts, not synthetic data

## Regeneration / 重新生成 / 再生成

To regenerate the test data with different samples:

```bash
cd /path/to/hierarchical_control_legal_transaltion_experiment
python scripts/sample_test_data.py
```

Modify the `seed` parameter in the script for different random samples.

---

**Generated**: October 7, 2025  
**Source**: Chinese Legal Text Corpus  
**License**: For testing purposes only


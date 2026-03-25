# 双语术语提取工具 (Bilingual Term Extractor)

[English](README.md) | [中文](README_zh.md) | [日本語](README_ja.md)

一个功能强大的AI驱动双语术语提取、归一化和标准化工具，专为法律、技术和专业文档设计。

## ✨ 核心特性

- 🤖 **AI驱动提取**: 使用先进的LLM（GPT-4、Claude、DeepSeek等）智能识别双语术语对
- 🔍 **质量控制**: 自动评估术语对齐质量，过滤低质量结果
- 📝 **智能归一化**: 
  - 中文：繁简统一、全称简称标准化、结构性标记归一化（第XX条）
  - 英文：单复数归一化、动词时态统一、结构性标记归一化（Article XX）
  - 日文：表记统一、送り仮名规范化、结构性标记归一化
- 🎯 **去重标准化**: 智能合并同义词变体，选择最佳翻译
- ⚡ **高性能**: 支持并发处理，适合大规模文档
- 🌐 **多语言支持**: 中文、英语、日语及其他语言

## 📦 安装

### 环境要求

- Python 3.8+
- OpenAI API密钥 或 Anthropic API密钥

### 快速安装

```bash
# 克隆项目
git clone https://github.com/wang-h/bilingual_term_extractor.git
cd bilingual_term_extractor

# 安装依赖
pip install -r requirements.txt

# 配置API密钥
export OPENAI_API_KEY="your-api-key-here"
# 或
export ANTHROPIC_API_KEY="your-api-key-here"
```

## 🚀 快速开始

### 基础用法

```python
import asyncio
from src.agents.bilingual_term_extract import BilingualTermExtractAgent
from src.agents.bilingual_term_quality_check import BilingualTermQualityCheckAgent
from src.agents.bilingual_term_normalization import TermNormalizationAgent
from src.agents.bilingual_term_standardization import BilingualTermStandardizationAgent

async def extract_terms():
    # 源文本（中文）
    source_text = """
    第三条 劳动者享有平等就业和选择职业的权利、取得劳动报酬的权利...
    """
    
    # 目标文本（英文）
    target_text = """
    Article 3: Workers shall have the right to employment on an equal basis...
    """
    
    # 第一阶段：提取术语
    extract_agent = BilingualTermExtractAgent(locale='zh')
    extracted = await extract_agent.run({
        'source_text': source_text,
        'target_text': target_text,
        'src_lang': 'zh',
        'tgt_lang': 'en'
    }, None)
    
    # 第二阶段：质量检查
    quality_agent = BilingualTermQualityCheckAgent(locale='zh')
    filtered = await quality_agent.run({
        'terms': [t.__dict__ for t in extracted],
        'source_text': source_text,
        'target_text': target_text,
        'src_lang': 'zh',
        'tgt_lang': 'en'
    }, None)
    
    # 第三阶段：归一化
    norm_agent = TermNormalizationAgent(locale='zh')
    normalized = await norm_agent.run({
        'terms': [t.__dict__ for t in filtered],
        'src_lang': 'zh',
        'tgt_lang': 'en'
    }, None)
    
    # 第四阶段：标准化
    std_agent = BilingualTermStandardizationAgent(locale='zh')
    final_terms = await std_agent.execute({
        'terms': [t.__dict__ for t in normalized]
    }, None)
    
    return final_terms

# 运行
asyncio.run(extract_terms())
```

### 运行示例

```bash
python term_extract.py test_data/sample_zh_en_100.json -o outputs --checkpoint outputs/checkpoint.json
```

## 📊 处理流程

```
原始双语文本
    ↓
[阶段1] 术语提取 (BilingualTermExtractAgent)
    ├─ AI识别术语对
    ├─ 提取上下文信息
    └─ 置信度评分
    ↓
[阶段2] 质量检查 (BilingualTermQualityCheckAgent)
    ├─ 语义一致性验证
    ├─ 术语准确性评估
    └─ 过滤低质量结果
    ↓
[阶段3] 术语归一化 (TermNormalizationAgent)
    ├─ 格式标准化
    │   ├─ 中文：繁简统一、"第36条"→"第XX条"
    │   ├─ 英文：单复数统一、"Article 36"→"Article XX"
    │   └─ 日文：表记统一、"第36条"→"第XX条"
    ├─ 时态统一（英文）
    └─ 全称简称统一
    ↓
[阶段4] 去重标准化 (BilingualTermStandardizationAgent)
    ├─ 按归一化结果去重
    ├─ 合并同义词变体
    └─ 选择最佳翻译
    ↓
最终标准化术语库
```

## 🎯 归一化规则

### 中文归一化

1. **繁简统一**: 協議 → 协议
2. **全称简称**: 有限公司 → 有限责任公司
3. **结构性标记**: 
   - 第36条 → 第XX条
   - 第三十六条 → 第XX条
   - 第40条第一项 → 第XX条第XX项
   - 第二章 → 第XX章
   - （一） → （XX）

### 英文归一化

1. **单复数统一**: contracts → contract/contracts
2. **动词时态**: terminated → terminate
3. **结构性标记**:
   - Article 36 → Article XX
   - Section 5 → Section XX
   - Chapter 3 → Chapter XX
   - Paragraph 2 → Paragraph XX

### 日语归一化

1. **表记统一**: けいやく → 契約
2. **送り仮名**: 内閣告示に従う
3. **结构性标记**:
   - 第36条 → 第XX条
   - 第三十六条 → 第XX条
   - 第2章 → 第XX章

## 📁 项目结构

```
bilingual_term_extractor/
├── src/
│   ├── agents/              # 核心Agent模块
│   │   ├── base.py         # 基础Agent类
│   │   ├── bilingual_term_extract.py
│   │   ├── bilingual_term_quality_check.py
│   │   ├── bilingual_term_normalization.py
│   │   └── bilingual_term_standardization.py
│   ├── lib/                 # 工具库
│   │   └── llm_client.py   # LLM客户端
│   └── workflows/           # 工作流
│       └── bilingual_term_extract.py
├── examples/                # 示例脚本
│   ├── simple_extract.py   # 简单示例
│   └── concurrent_bilingual_term_extract_v2.py  # 并发处理
├── outputs/                 # 输出目录
├── requirements.txt
├── README.md               # 英文文档
├── README_zh.md            # 中文文档
└── README_ja.md            # 日文文档
```

## ⚙️ 配置选项

### LLM配置

支持以下LLM提供商：

- OpenAI (GPT-4, GPT-4-turbo, GPT-3.5)
- Anthropic (Claude-3.5-sonnet, Claude-3-opus)
- 其他OpenAI兼容API

### 术语提取配置

```python
# 质量检查批处理大小
batch_size = 10

# 每个源术语保留的最大目标术语数
max_targets_per_source = 3

# 评分权重
confidence_weight = 0.4
quality_weight = 0.6
```

## 📊 输出格式

标准化后的术语输出示例：

```json
{
  "source_term": "劳动报酬",
  "target_term": "remuneration for work",
  "original_source_term": "劳动报酬",
  "original_target_term": "remuneration for work",
  "category": "法律概念",
  "confidence": 0.95,
  "quality_score": 0.92,
  "combined_score": 0.93,
  "law": "劳动法",
  "domain": "LaborLaw",
  "year": 1995,
  "occurrence_count": 3
}
```

## 🔧 高级用法

### 并发批量处理

使用`concurrent_bilingual_term_extract_v2.py`进行大规模文档处理：

```bash
python examples/concurrent_bilingual_term_extract_v2.py \
    --input data/parallel_texts.json \
    --output outputs/ \
    --max-workers 5
```

### 自定义归一化规则

通过修改Agent中的prompt模板来自定义归一化行为：

```python
# 在 TermNormalizationAgent 中添加自定义规则
custom_rules = """
7. **自定义规则**: 您的特定领域规则
   - 例如：专业术语处理
"""
```

## 🤝 贡献

欢迎贡献！请：

1. Fork本项目
2. 创建特性分支 (`git checkout -b feature/AmazingFeature`)
3. 提交更改 (`git commit -m 'Add some AmazingFeature'`)
4. 推送到分支 (`git push origin feature/AmazingFeature`)
5. 开启Pull Request

## 📄 许可证

本项目采用 MIT 许可证 - 详见 [LICENSE](LICENSE) 文件

## 📧 联系方式

- 项目主页: [https://github.com/wang-h/bilingual_term_extractor](https://github.com/wang-h/bilingual_term_extractor)
- 问题反馈: [Issues](https://github.com/wang-h/bilingual_term_extractor/issues)

## 🙏 致谢

- OpenAI for GPT models
- Anthropic for Claude models
- 所有贡献者

---

**注意**: 使用本工具需要有效的LLM API密钥。请确保遵守相关服务条款。


# バイリンガル用語抽出ツール (Bilingual Term Extractor)

[English](README.md) | [中文](README_zh.md) | [日本語](README_ja.md)

法律、技術、専門文書向けに設計された、AI駆動のバイリンガル用語抽出・正規化・標準化ツールです。

## ✨ 主要機能

- 🤖 **AI駆動抽出**: 先進的なLLM（GPT-4、Claude、DeepSeekなど）を使用してバイリンガル用語ペアを自動識別
- 🔍 **品質管理**: 用語アライメントの品質を自動評価し、低品質な結果をフィルタリング
- 📝 **インテリジェント正規化**: 
  - 中国語：繁体字・簡体字統一、構造的マーカー正規化（第XX条）
  - 英語：単数・複数形正規化、動詞時制統一、構造的マーカー正規化（Article XX）
  - 日本語：表記統一、送り仮名規範化、構造的マーカー正規化（第XX条）
- 🎯 **重複排除・標準化**: 類義語の変形を自動統合し、最適な翻訳を選択
- ⚡ **高性能**: 大規模文書の並行処理をサポート
- 🌐 **多言語対応**: 中国語、英語、日本語など

## 📦 インストール

### 必要要件

- Python 3.8以上
- OpenAI APIキー または Anthropic APIキー

### クイックインストール

```bash
# リポジトリのクローン
git clone https://github.com/wang-h/bilingual_term_extractor.git
cd bilingual_term_extractor

# 依存関係のインストール
pip install -r requirements.txt

# APIキーの設定
export OPENAI_API_KEY="your-api-key-here"
# または
export ANTHROPIC_API_KEY="your-api-key-here"
```

## 🚀 クイックスタート

### 基本的な使用方法

```python
import asyncio
from src.agents.bilingual_term_extract import BilingualTermExtractAgent
from src.agents.bilingual_term_quality_check import BilingualTermQualityCheckAgent
from src.agents.bilingual_term_normalization import TermNormalizationAgent
from src.agents.bilingual_term_standardization import BilingualTermStandardizationAgent

async def extract_terms():
    # ソーステキスト（中国語）
    source_text = """
    第三条 劳动者享有平等就业和选择职业的权利、取得劳动报酬的权利...
    """
    
    # ターゲットテキスト（英語）
    target_text = """
    Article 3: Workers shall have the right to employment on an equal basis...
    """
    
    # ステージ1：用語抽出
    extract_agent = BilingualTermExtractAgent(locale='zh')
    extracted = await extract_agent.run({
        'source_text': source_text,
        'target_text': target_text,
        'src_lang': 'zh',
        'tgt_lang': 'en'
    }, None)
    
    # ステージ2：品質チェック
    quality_agent = BilingualTermQualityCheckAgent(locale='zh')
    filtered = await quality_agent.run({
        'terms': [t.__dict__ for t in extracted],
        'source_text': source_text,
        'target_text': target_text,
        'src_lang': 'zh',
        'tgt_lang': 'en'
    }, None)
    
    # ステージ3：正規化
    norm_agent = TermNormalizationAgent(locale='zh')
    normalized = await norm_agent.run({
        'terms': [t.__dict__ for t in filtered],
        'src_lang': 'zh',
        'tgt_lang': 'en'
    }, None)
    
    # ステージ4：標準化
    std_agent = BilingualTermStandardizationAgent(locale='zh')
    final_terms = await std_agent.execute({
        'terms': [t.__dict__ for t in normalized]
    }, None)
    
    return final_terms

# 実行
asyncio.run(extract_terms())
```

### サンプルの実行

```bash
python term_extract.py test_data/sample_zh_en_100.json -o outputs --checkpoint outputs/checkpoint.json
```

## 📊 処理パイプライン

```
生バイリンガルテキスト
    ↓
[ステージ1] 用語抽出 (BilingualTermExtractAgent)
    ├─ AIによる用語ペア識別
    ├─ コンテキスト情報の抽出
    └─ 信頼度スコアリング
    ↓
[ステージ2] 品質チェック (BilingualTermQualityCheckAgent)
    ├─ 意味的一貫性の検証
    ├─ 用語精度の評価
    └─ 低品質結果のフィルタリング
    ↓
[ステージ3] 用語正規化 (TermNormalizationAgent)
    ├─ 形式の標準化
    │   ├─ 中国語：繁体字・簡体字統一、「第36条」→「第XX条」
    │   ├─ 英語：単数・複数形統一、「Article 36」→「Article XX」
    │   └─ 日本語：表記統一、「第36条」→「第XX条」
    ├─ 時制統一（英語）
    └─ 略語標準化
    ↓
[ステージ4] 重複排除・標準化 (BilingualTermStandardizationAgent)
    ├─ 正規化形式による重複排除
    ├─ 類義語変形の統合
    └─ 最適な翻訳の選択
    ↓
最終標準化用語集
```

## 🎯 正規化ルール

### 中国語正規化

1. **繁体字・簡体字統一**: 協議 → 协议
2. **略語標準化**: 有限公司 → 有限责任公司
3. **構造的マーカー**: 
   - 第36条 → 第XX条
   - 第三十六条 → 第XX条
   - 第40条第一项 → 第XX条第XX項
   - 第二章 → 第XX章
   - （一） → （XX）

### 英語正規化

1. **単数・複数形統一**: contracts → contract/contracts
2. **動詞時制統一**: terminated → terminate
3. **構造的マーカー**:
   - Article 36 → Article XX
   - Section 5 → Section XX
   - Chapter 3 → Chapter XX
   - Paragraph 2 → Paragraph XX

### 日本語正規化

1. **表記統一**: けいやく → 契約
2. **送り仮名**: 内閣告示に従う
3. **構造的マーカー**:
   - 第36条 → 第XX条
   - 第三十六条 → 第XX条
   - 第2章 → 第XX章

## 📁 プロジェクト構造

```
bilingual_term_extractor/
├── src/
│   ├── agents/              # コアAgentモジュール
│   │   ├── base.py         # 基底Agentクラス
│   │   ├── bilingual_term_extract.py
│   │   ├── bilingual_term_quality_check.py
│   │   ├── bilingual_term_normalization.py
│   │   └── bilingual_term_standardization.py
│   ├── lib/                 # ユーティリティライブラリ
│   │   └── llm_client.py   # LLMクライアント
│   └── workflows/           # ワークフロー
│       └── bilingual_term_extract.py
├── examples/                # サンプルスクリプト
│   ├── simple_extract.py   # シンプルなサンプル
│   └── concurrent_bilingual_term_extract_v2.py  # 並行処理
├── outputs/                 # 出力ディレクトリ
├── requirements.txt
├── README.md               # 英語ドキュメント
├── README_zh.md            # 中国語ドキュメント
└── README_ja.md            # 日本語ドキュメント
```

## ⚙️ 設定オプション

### LLM設定

以下のLLMプロバイダーをサポート：

- OpenAI (GPT-4, GPT-4-turbo, GPT-3.5)
- Anthropic (Claude-3.5-sonnet, Claude-3-opus)
- その他のOpenAI互換API

### 用語抽出設定

```python
# 品質チェックバッチサイズ
batch_size = 10

# ソース用語ごとの最大ターゲット用語数
max_targets_per_source = 3

# スコアリングの重み
confidence_weight = 0.4
quality_weight = 0.6
```

## 📊 出力形式

標準化された用語の出力例：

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
  "law": "労働法",
  "domain": "LaborLaw",
  "year": 1995,
  "occurrence_count": 3
}
```

## 🔧 高度な使用法

### 並行バッチ処理

大規模文書処理には`concurrent_bilingual_term_extract_v2.py`を使用：

```bash
python examples/concurrent_bilingual_term_extract_v2.py \
    --input data/parallel_texts.json \
    --output outputs/ \
    --max-workers 5
```

### カスタム正規化ルール

Agentのプロンプトテンプレートを変更して正規化動作をカスタマイズ：

```python
# TermNormalizationAgentにカスタムルールを追加
custom_rules = """
7. **カスタムルール**: ドメイン固有のルール
   - 例：専門用語の処理
"""
```

## 🤝 貢献

貢献を歓迎します！以下の手順でお願いします：

1. リポジトリをフォーク
2. 機能ブランチを作成 (`git checkout -b feature/AmazingFeature`)
3. 変更をコミット (`git commit -m 'Add some AmazingFeature'`)
4. ブランチにプッシュ (`git push origin feature/AmazingFeature`)
5. プルリクエストを開く

## 📄 ライセンス

このプロジェクトはMITライセンスの下でライセンスされています - 詳細は[LICENSE](LICENSE)ファイルを参照してください

## 📧 連絡先

- プロジェクトホームページ: [https://github.com/wang-h/bilingual_term_extractor](https://github.com/wang-h/bilingual_term_extractor)
- 問題報告: [Issues](https://github.com/wang-h/bilingual_term_extractor/issues)

## 🙏 謝辞

- OpenAI for GPTモデル
- Anthropic for Claudeモデル
- すべての貢献者

---

**注意**: このツールを使用するには有効なLLM APIキーが必要です。関連する利用規約に従ってください。


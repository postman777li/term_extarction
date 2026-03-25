"""
Term Normalization Agent - Handle duplicate terms, normalize term format
"""
from typing import List, Dict, Any, Optional
import logging
from dataclasses import dataclass

from .base import BaseAgent, AgentConfig, AgentRunContext

logger = logging.getLogger(__name__)


@dataclass
class NormalizedTerm:
    """Normalized term"""
    source_term: str
    target_term: str
    normalized_source: str
    normalized_target: str
    confidence: float
    category: str
    source_context: str
    target_context: str
    quality_score: float
    is_valid: bool
    law: str
    domain: str
    year: str
    entry_id: str
    normalization_notes: str = ""


class TermNormalizationAgent(BaseAgent):
    """Term normalization agent"""
    
    def __init__(self, locale: str = 'zh'):
        super().__init__(AgentConfig(
            name='preprocess:bilingual-term-normalization',
            role='bilingual_terminology_normalizer',
            domain='preprocess',
            specialty='bilingual_term_normalization',
            quality='review',
            locale=locale
        ))

    async def execute(self, input_data: Dict[str, Any], ctx: Optional[AgentRunContext] = None) -> List[NormalizedTerm]:
        """Execute term normalization"""
        return await self.run(input_data, ctx)
    
    async def run(self, input_data: Dict[str, Any], context: Optional[Dict[str, Any]] = None) -> List[NormalizedTerm]:
        """Run term normalization - Use LLM for intelligent normalization (including merging same term variants)"""
        terms = input_data.get('terms', [])
        src_lang = input_data.get('src_lang', 'zh')
        tgt_lang = input_data.get('tgt_lang', 'en')
        batch_size = input_data.get('batch_size', 50)
        
        logger.info(f"Starting term normalization, input term count: {len(terms)}")
        
        if not terms:
            return []
        
        normalized_terms = []
        
        # Batch processing, use LLM for intelligent normalization (LLM will automatically handle merging same term variants)
        for i in range(0, len(terms), batch_size):
            batch = terms[i:i + batch_size]
            logger.info(f"Processing batch {i//batch_size + 1}/{(len(terms)-1)//batch_size + 1}: {len(batch)} terms")
            
            # Use LLM for intelligent normalization
            batch_normalized = await self._normalize_batch_with_llm(batch, src_lang, tgt_lang)
            normalized_terms.extend(batch_normalized)
        
        logger.info(f"Normalization completed, output term count: {len(normalized_terms)}")
        
        # ✅ No longer do rule-based deduplication, LLM has already handled merging same term variants during normalization
        return normalized_terms
    
    async def _normalize_batch_with_llm(self, batch: List[Dict[str, Any]], src_lang: str, tgt_lang: str) -> List[NormalizedTerm]:
        """Use LLM to intelligently normalize batch of terms (call different subfunctions based on language)"""
        # Normalize source and target language terms separately
        source_terms = [term.get('source_term', '') for term in batch]
        target_terms = [term.get('target_term', '') for term in batch]
        
        # Call corresponding normalization function based on language
        normalized_sources = await self._normalize_terms_by_language(source_terms, src_lang)
        normalized_targets = await self._normalize_terms_by_language(target_terms, tgt_lang)
        
        # Validate and create normalized term objects
        normalized_terms = []
        for i, term in enumerate(batch):
            source_term = term.get('source_term', '')
            target_term = term.get('target_term', '')
            
            normalized_source = normalized_sources[i]
            normalized_target = normalized_targets[i]
            
            # Validate normalization results
            if not self._is_valid_normalization(source_term, normalized_source, is_english=(src_lang == 'en')):
                logger.warning(f"⚠️ Invalid normalization: '{source_term}' -> '{normalized_source}', using original term")
                normalized_source = source_term
            
            if not self._is_valid_normalization(target_term, normalized_target, is_english=(tgt_lang == 'en')):
                logger.warning(f"⚠️ Invalid normalization: '{target_term}' -> '{normalized_target}', using original term")
                normalized_target = target_term
            
            normalized_terms.append(self._create_normalized_term(
                term,
                normalized_source,
                normalized_target,
                notes=""
            ))
        
        return normalized_terms
    
    async def _normalize_terms_by_language(self, terms: List[str], lang: str) -> List[str]:
        """Call corresponding normalization function based on language type"""
        if lang == 'zh':
            return await self._normalize_chinese(terms)
        elif lang == 'en':
            return await self._normalize_english(terms)
        elif lang == 'ja':
            return await self._normalize_japanese(terms)
        else:
            logger.warning(f"Unknown language type: {lang}, using generic normalization")
            return await self._normalize_generic(terms, lang)
    
    async def _normalize_chinese(self, terms: List[str]) -> List[str]:
        """Chinese term normalization (handle variants of same term, do not merge different terms)"""
        if not terms:
            return []
        
        terms_text = "\n".join([f"{i+1}. {term}" for i, term in enumerate(terms)])
        
        messages = [
            {
                "role": "system",
                "content": """你是专业的中文法律术语归一化专家，专注于为法律术语词典提供准确、规范的术语处理。

**中文法律术语归一化规则**：

1. **繁简统一**：将所有术语统一为简体中文。
   - 例如："協議" → "协议"

2. **格式清理**：仅移除术语前后多余空格，保留内部空格和所有标点符号。
   - 例如：" 合 同 " → "合同"

3. **错别字校正**：根据权威法律文本校正常见错别字或异体字。
   - 例如："其它" → "其他"，"帐户" → "账户"

4. **全称简称统一**：对于有全称和简称的术语，统一使用全称。
   - 例如："有限公司" → "有限责任公司"

5. **🔥 结构性标记归一化 - 重要规则**：
   - **将法条编号、章节编号中的具体数字统一替换为XX**：
     - 例如："第36条" → "第XX条"
     - 例如："第三十六条" → "第XX条"
     - 例如："第40条第一项" → "第XX条第XX项"
     - 例如："第87条" → "第XX条"
     - 例如："第二章" → "第XX章"
     - 例如："第五节" → "第XX节"
     - 例如："（一）" → "（XX）"
     - 例如："（二）" → "（XX）"
   - 这样可以将所有相同类型的结构性标记统一归一化，便于去重和管理

6. **🔥 不要合并不同术语 - 关键规则**：
   - **不要合并不同的术语**，即使它们意思相近：
     - ❌ 错误：合并"工会"和"劳工组织" → 这是两个不同的术语！
     - ❌ 错误：合并"合同"和"协议" → 这是两个不同的术语！
     - ❌ 错误：合并"律师"和"法律顾问" → 这是两个不同的术语！

7. **禁止删词**：绝不删除"的"、"之"等助词，以免影响法律语义。

**重要 - 一一对应关系**：
- **每个输入术语必须有且仅有一个输出术语**
- 输出数量必须等于输入数量
- 独立处理每个术语
- 示例：如果输入有"有限公司"和"有限责任公司"，输出应该都是"有限责任公司"（去重在后续阶段处理）

返回JSON格式：
{
    "normalized": ["术语1", "术语2", ...]
}"""
            },
            {
                "role": "user",
                "content": f"""请归一化以下{len(terms)}个中文法律术语：

关键要求：
- 独立处理每个术语
- 输出数量必须等于输入数量（{len(terms)}个术语）
- 转换繁体为简体，统一简称为全称
- 不要合并不同的术语（如"工会"和"劳工组织"是不同术语）

{terms_text}

请严格按照JSON格式返回恰好{len(terms)}个归一化后的术语。"""
            }
        ]
        
        try:
            result = await self.call_llm_json(messages)
            return self._parse_normalized_result(result, terms)
        except Exception as e:
            logger.error(f"Chinese normalization failed: {e}, using original terms")
            return terms
    
    async def _normalize_english(self, terms: List[str]) -> List[str]:
        """English term normalization (handle variants of same term, do not merge different terms)"""
        if not terms:
            return []
        
        terms_text = "\n".join([f"{i+1}. {term}" for i, term in enumerate(terms)])
        
        messages = [
            {
                "role": "system",
                "content": """You are a professional legal terminology normalization expert, tasked with preparing terms for a legal dictionary.

**English Legal Terminology Normalization Rules**:

1.  **🔥 Plural/Singular Normalization - CRITICAL RULE**:
    *   **If the input term is in plural form**, normalize it to the singular form and output as "singular/plural" (using a slash to connect both forms):
        *   Example: `"contracts"` → `"contract/contracts"`
        *   Example: `"trade unions"` → `"trade union/trade unions"`
        *   Example: `"attorneys"` → `"attorney/attorneys"`
        *   Example: `"parties"` → `"party/parties"`
        *   Example: `"companies"` → `"company/companies"`
    *   **Handle compound terms** similarly:
        *   Example: `"employment contracts"` → `"employment contract/employment contracts"`
        *   Example: `"criminal defendants"` → `"criminal defendant/criminal defendants"`
    *   **For irregular plurals**, apply the same logic:
        *   Example: `"children"` → `"child/children"`
        *   Example: `"men"` → `"man/men"`
    *   **If the input term is in singular form**, output it as is (do not add plural form):
        *   Example: `"contract"` → `"contract"`
        *   Example: `"attorney"` → `"attorney"`
    *   **Exception**: For fixed legal terms or proper nouns that are inherently plural, keep them as is without adding singular form:
        *   Example: `"United States"` → `"United States"`
        *   Example: `"Securities and Exchange Commission"` → `"Securities and Exchange Commission"`
        *   Example: `"civil rights"` → `"civil rights"`

2.  **🔥 Verb Tense Normalization - CRITICAL RULE**:
    *   **Convert all verbs to their base form (infinitive without "to")**:
        *   Example: `"terminated"` → `"terminate"`
        *   Example: `"terminating"` → `"terminate"`
        *   Example: `"terminates"` → `"terminate"`
        *   Example: `"applied"` → `"apply"`
        *   Example: `"applying"` → `"apply"`
        *   Example: `"executed"` → `"execute"`
        *   Example: `"executing"` → `"execute"`
    *   **For verb phrases**, normalize the verb to base form:
        *   Example: `"being terminated"` → `"be terminated"` (or better: just `"terminate"` if it's a legal term)
        *   Example: `"has been executed"` → `"execute"`
    *   **Note**: If the term is a noun derived from a verb (gerund used as noun), keep the gerund form:
        *   Example: `"termination"` → `"termination"` (this is a noun, not a verb)
        *   Example: `"execution"` → `"execution"` (this is a noun, not a verb)

3.  **🔥 Structural Markers Normalization - IMPORTANT RULE**:
    *   **Replace specific numbers in article/chapter references with XX**:
        *   Example: `"Article 36"` → `"Article XX"`
        *   Example: `"Article 38"` → `"Article XX"`
        *   Example: `"Section 5"` → `"Section XX"`
        *   Example: `"Chapter 3"` → `"Chapter XX"`
        *   Example: `"Paragraph 2"` → `"Paragraph XX"`
        *   Example: `"Item (1)"` → `"Item (XX)"`
        *   Example: `"(a)"` → `"(XX)"`
    *   This unifies all structural markers for easier deduplication

4.  **Case Handling**:
    *   Convert purely generic legal terms to lowercase.
        *   Example: `"Contract"` → `"contract"`, `"Tort"` → `"tort"`
    *   **Preserve the capitalization** of proper nouns, established legal doctrines, and official names.
        *   Example: `"Supreme Court"`, `"Due Process Clause"`, `"Miranda rights"`

4.  **Whitespace & Format Cleaning**: Remove leading/trailing whitespace, normalize internal spacing (e.g., collapse multiple spaces to one).
    *   Example: `"  contract  "` → `"contract"`, `"employment   contract"` → `"employment contract"`

5.  **Spelling Variants**:
    *   Standardize to predominant American English form (unless specified otherwise):
        *   Example: `"judgement"` → `"judgment"`
        *   Example: `"colour"` → `"color"`

6.  **🔥 DO NOT Merge Different Terms - CRITICAL RULE**:
    *   **DO NOT merge different terms**, even if similar or synonymous. Treat each term independently:
        *   ❌ Wrong: Merge `"agreement"` and `"contract"` → Keep both as separate terms!
        *   ❌ Wrong: Merge `"lawyer"` and `"attorney"` → Keep both as separate terms!
        *   ❌ Wrong: Merge `"mediator"` and `"arbitrator"` → Keep both as separate terms!

**IMPORTANT - One-to-One Mapping**:
- **Each input term MUST have exactly one output term**
- Output count MUST equal input count
- Process each term independently (de-duplication happens later in the dictionary process)
- Example: If input has both "contract" and "contracts", output will be "contract" and "contract/contracts" respectively

Return JSON format:
{
    "normalized": ["term1", "term2", ...]
}"""
            },
            {
                "role": "user",
                "content": f"""Please normalize the following {len(terms)} English legal terms:

CRITICAL REQUIREMENTS:
- Process each term independently
- Output count MUST equal input count ({len(terms)} terms)
- Convert plurals to "singular/plural" format
- Convert verb tenses to base form (infinitive)
- Replace numbers in structural markers with XX (e.g., "Article 36" → "Article XX")
- DO NOT merge different terms

{terms_text}

Return strictly in JSON format with exactly {len(terms)} normalized terms."""
            }
        ]
        
        try:
            result = await self.call_llm_json(messages)
            return self._parse_normalized_result(result, terms)
        except Exception as e:
            logger.error(f"English normalization failed: {e}, using original terms")
            return terms
    
#     async def _normalize_japanese(self, terms: List[str]) -> List[str]:
#         """Japanese term normalization"""
#         if not terms:
#             return []
#
#         terms_text = "\n".join([f"{i+1}. {term}" for i, term in enumerate(terms)])
#
#         messages = [
#             {
#                 "role": "system",
#                 "content": """あなたは日本語法律用語の正規化専門家です。法律辞典構築を目的として、正確で規範的な用語処理を行います。
#
# **日本語法律用語正規化ルール**：
#
# 1. **表記統一**：
#    - ひらがな・カタカナ表記は、権威ある法律文献（六法全書、判例集等）に基づき標準漢字表記に統一します。
#      - 例：「けいやく」 → 「契約」
#    - **ただし**、法律上で確定したカタカナ語はそのまま保持します。
#      - 例：「ノンコンテンション条項」は変更しない
#
# 2. **送り仮名統一**：
#    - 内閣告示「送り仮名の付け方」及び法律分野の慣例に従って統一します。
#      - 例：「うけとり」 → 「受領」、「うけわたし」 → 「受渡」
#
# 3. **誤字・異体字修正**：
#    - 明らかな誤字や異体字を標準形に修正します。
#      - 例：「其他」 → 「その他」、「弁償」 → 「弁償」（「賠償」と意味が異なるため注意）
#
# 4. **略語と正式名称**：
#    - 略語は正式名称に統一しますが、両方が別個の用語として認識される場合は保持します。
#      - 例：「民訴」 → 「民事訴訟法」
#      - 例：「会社法」と「会社法施行規則」は別々の用語として保持
#
# 5. **🔥 構造的マーカーの正規化 - 重要ルール**：
#    - **条文番号や章節番号の具体的な数字をXXに統一します**：
#      - 例：「第36条」 → 「第XX条」
#      - 例：「第三十六条」 → 「第XX条」
#      - 例：「第40条第1項」 → 「第XX条第XX項」
#      - 例：「第2章」 → 「第XX章」
#      - 例：「第5節」 → 「第XX節」
#      - 例：「（一）」 → 「（XX）」
#      - 例：「（二）」 → 「（XX）」
#    - これにより同種の構造的マーカーを統一し、重複排除が容易になります
#
# 6. **同義語処理 - 重要ルール**：
#    - **原則として同義語は統一しません**。法律上、微妙な意味の違いがあるためです。
#      - 例：「弁護士」と「弁護人」は統一しない（「弁護人」は刑事事件に特化）
#      - 例：「契約」と「合意」は統一しない（法的効力が異なる）
#    - 統一するのは、完全に同義で且つ一方が標準形と明確に判断できる場合のみです。
#
# 7. **削除禁止**：
#    - 「の」、「こと」などの助詞や、冗長に見える表現も絶対に削除しません。
#      - 例：「契約の解除」を「契約解除」に短縮しない
#
# **重要**：正規化に疑義がある場合、特に同義語や表記の判断に迷う場合は、**必ず元の用語を保持してください**。法律用語の完全性と正確性が最優先です。
#
# JSON形式で返答：
# {
#     "normalized": ["用語1", "用語2", ...]
# }"""
#             },
#             {
#                 "role": "user",
#                 "content": f"""以下の{len(terms)}個の日本語法律用語を正規化してください：
#
# {terms_text}
#
# JSON形式で厳密に返答してください。数は入力と一致する必要があります。"""
#             }
#         ]
#
#         try:
#             result = await self.call_llm_json(messages)
#             return self._parse_normalized_result(result, terms)
#         except Exception as e:
#             logger.error(f"Japanese normalization failed: {e}, using original terms")
#             return terms
#
    async def _normalize_japanese(self, terms: List[str]) -> List[str]:
        """Japanese term normalization based on advanced linguistic rules."""
        if not terms:
            return []

        terms_text = "\n".join([f"{i + 1}. {term}" for i, term in enumerate(terms)])

        messages = [
            {
                "role": "system",
                "content": """あなたは、日本語の法律・技術用語を正規化（normalize）する高度な専門家AIです。提供されたルールに厳密に従い、用語の表記揺れを吸収しつつ、重要な文法情報を保持してください。

### 日本語术语正規化ルール

1.  **カタカナ変換ルール**:
    * 一般語彙のカタカナはそのまま保持します（例: サービス → サービス）。
    * 外来語の固有名詞（地名、人名など）はカタカナを保持します（例: アメリカ）。
    * 技術用語中の外来語はカタカナを保持します。

2.  **助詞処理（保守原則）**:
    * 法律用語や複合語に含まれる助詞（例: 「に関する」、「についての」、「の」）は**絶対に保持**します。
    * 文法的に意味をなさない、単独で存在する冗長な文末助詞のみを慎重に除去します。

3.  **動詞活用統一（括弧保存法）- 最重要ルール**:
    * サ変動詞（名詞＋する）の活用形を統一し、動詞の原形を括弧で補完します。
        * 例: `研究` / `研究する` / `研究している` → `研究(する)`
        * 例: `管理` / `管理する` / `管理している` → `管理(する)`
        * 例: `データ分析` / `データ分析をする` → `データ分析(する)`
        * 例: `実施` / `実施する` / `実施している` → `実施(する)`
    * 動詞の時制を統一します。
        * 例: `行っている調査` → `行う(調査)`
    * **【重要】** 語態（受身：される、使役：させる）や、可能性（され得る）などの法的に重要な文法形式は**絶対に変更せず、完全に保持**します。
        * 例: `管理されている機関` → `管理されている機関` (保持)
        * 例: `され得る` → `され得る` (保持)

4.  **敬語処理**:
    * 法律・行政文書における敬語形式は**完全に保持**します。

5.  **送り仮名標準化**:
    * 一般的な送り仮名の表記揺れを統一します。
        * 例: `行う` / `行なう` → `行う`

6.  **スペースと記号**:
    * 全角スペースを半角スペースに統一し、単語間の不要なスペースを一つにまとめます。
    * 長音記号の揺れを統一します（例: `ー`, `〜`, `～` → `ー`）。

7.  **固有名詞と複合語**:
    * 固有名詞（機関名、法律名、地名など）は**完全に原形を保持**します。
        * 例: `国家エネルギー局` → `国家エネルギー局`
    * 専門用語の完全性を保持し、不要な分割や結合は行いません。

**あなたのタスク**:
- 上記のルール、特に「動詞活用統一（括弧保存法）」に厳密に従ってください。
- 各用語を独立して正規化し、入力と出力の用語数を完全に一致させてください。
- **判断に不確実な点がある場合は、保守原則に従い、必ず元の用語をそのまま出力してください。**

JSON形式で返答してください：
{
    "normalized": ["用語1", "用語2", ...]
}"""
            },
            {
                "role": "user",
                "content": f"""以下の{len(terms)}個の日本語法律用語を正規化してください：

{terms_text}

JSON形式で厳密に返答してください。数は入力と一致する必要があります。"""
            }
        ]

        try:
            result = await self.call_llm_json(messages)
            return self._parse_normalized_result(result, terms)
        except Exception as e:
            logger.error(f"Japanese normalization failed: {e}, using original terms")
            return terms

    async def _normalize_generic(self, terms: List[str], lang: str) -> List[str]:
        """Generic normalization (for other languages)"""
        if not terms:
            return []

        terms_text = "\n".join([f"{i+1}. {term}" for i, term in enumerate(terms)])

        messages = [
            {
                "role": "system",
                "content": f"""You are a legal terminology normalization expert for {lang}.

**Normalization Rules**:
1. Format cleaning: Remove extra spaces and standardize punctuation
2. Preserve meaning: Normalized term must be highly related to original (at least 80% overlap)
3. Standard form: Use the most standard expression

**Important**: If unable to normalize, return the original term!

Return JSON format:
{{
    "normalized": ["term1", "term2", ...]
}}"""
            },
            {
                "role": "user",
                "content": f"""Please normalize the following {len(terms)} legal terms:

{terms_text}

Return strictly in JSON format, the count must match the input."""
            }
        ]

        try:
            result = await self.call_llm_json(messages)
            return self._parse_normalized_result(result, terms)
        except Exception as e:
            logger.error(f"{lang} normalization failed: {e}, using original terms")
            return terms

    # async def _normalize_japanese(self, terms: List[str]) -> List[str]:
    #     """Japanese term normalization - Enhanced for legal specific variants"""
    #     if not terms:
    #         return []
    #
    #     terms_text = "\n".join([f"{i + 1}. {term}" for i, term in enumerate(terms)])
    #
    #     messages = [
    #         {
    #             "role": "system",
    #             "content": """あなたは日本語法律用語の正規化（Normalization）を専門とする高度なAIアシスタントです。法律用語データベースの品質と一貫性を向上させるため、以下の厳格なルールに従って、入力された用語リストを正規化してください。
    #
    # **最重要目的：** 意味的に同一であるが表記が異なる用語変体を、単一の「代表形」に統一すること。
    #
    # **日本語法律用語正規化の厳格ルール：**
    #
    # 1.  **表記の統一（最優先）：**
    #     * **新旧字体・異体字の統一：** 常用漢字表および法務省の標準的な用法に基づき、旧字体や異体字を新字体に統一します。（例：「辨済」→「弁済」、「證券」→「証券」）
    #     * **送り仮名の統一：** 内閣告示「送り仮名の付け方」および法律分野の慣例に従い、送り仮名を統一します。（例：「うけ負う」→「請け負う」、「とり消す」→「取り消す」）
    #     * **カタカナ・ひらがな表記の統一：** 一般的な法律用語は、標準的な漢字表記に統一します。（例：「けいやく」→「契約」）。ただし、外来語や法律でカタカナが正式名称とされている場合は保持します。（例：「インターネット」）
    #
    # 2.  **構造的マーカーの正規化（重要）：**
    #     * 条文番号、項番号、号番号などの具体的な数字を、すべて`XX`に置換します。これにより、同じ構造を持つが番号が違うだけの用語を同一と見なせるようにします。
    #         * 例：「第三十六条」→「第XX条」
    #         * 例：「第40条第1項」→「第XX条第XX項」
    #         * 例：「（一）」→「（XX）」
    #
    # 3.  **意味的変体の統一（核心ルール）：**
    #     * **「の」の有無の統一：** 法律概念として同一の場合、「の」が含まれる形と含まれない形を、より一般的または正式な形に統一します。一般的には「の」を省略した形を代表形とします。
    #         * 例：「契約の解除」と「契約解除」→「契約解除」に統一
    #         * 例：「意思の表示」と「意思表示」→「意思表示」に統一
    #     * **動詞の活用形の統一：** 法律行為を表す動詞は、辞書形（原形）または名詞形に統一します。
    #         * 例：「締結する」→「締結」
    #         * 例：「差し押さえる」→「差押え」
    #
    # 4.  **禁止事項（厳守）：**
    #     * **異なる概念の統合は絶対にしない：** 意味が近いだけの異なる法律用語を統合してはいけません。（例：「弁護士」と「弁護人」は別々の用語として保持。「契約」と「合意」も同様。）
    #     * **過度な単純化の禁止：** 法律上の意味合いを損なうような単純化は行わないでください。
    #
    # **出力要件：**
    # * 入力された各用語に対して、必ず1つの正規化された用語を出力してください。**入力と出力の用語数は完全に一致しなければなりません。**
    # * 最終的な出力は、以下のJSON形式で、`normalized`キーの値が正規化された用語のリストとなるようにしてください。
    #
    # **JSON出力形式：**
    # {
    #     "normalized": ["正規化された用語1", "正規化された用語2", ...]
    # }"""
    #         },
    #         {
    #             "role": "user",
    #             "content": f"""以下の{len(terms)}個の日本語法律用語を、提供された厳格なルールに従って正規化してください。特に、表記の揺れ（新旧字体、送り仮名）、構造的マーカー（条文番号）、意味的変体（「の」の有無、動詞活用形）の統一を徹底してください。入力と出力の用語数が完全に一致するように、JSON形式で結果を返してください。
    #
    # {terms_text}"""
    #         }
    #     ]
    #
    #     try:
    #         result = await self.call_llm_json(messages)
    #         return self._parse_normalized_result(result, terms)
    #     except Exception as e:
    #         logger.error(f"Japanese normalization failed with new prompt: {e}, using original terms")
    #         return terms



    def _parse_normalized_result(self, result: Dict[str, Any], original_terms: List[str]) -> List[str]:
        """Parse normalization result returned by LLM (require one-to-one correspondence)"""
        if 'error' in result:
            logger.warning(f"LLM returned error: {result['error']}")
            return original_terms
        
        if 'raw' in result:
            import json as json_lib
            try:
                result = json_lib.loads(result['raw'])
            except json_lib.JSONDecodeError as e:
                logger.warning(f"JSON parsing failed: {e}")
                return original_terms
        
        normalized_list = result.get('normalized', [])
        
        if not normalized_list:
            logger.warning(f"Returned empty list")
            return original_terms
        
        # ✅ Require input and output counts to match strictly
        if len(normalized_list) != len(original_terms):
            logger.warning(f"⚠️ Returned count mismatch: expected {len(original_terms)}, actual {len(normalized_list)}, using original terms")
            return original_terms
        
        return normalized_list
    
    def _fallback_normalize_batch(self, batch: List[Dict[str, Any]], src_lang: str, tgt_lang: str) -> List[NormalizedTerm]:
        """Fallback: Use rules for format normalization"""
        normalized_terms = []
        for term in batch:
            source_term = term.get('source_term', '')
            target_term = term.get('target_term', '')
            
            normalized_source = self._normalize_term_format(source_term, is_english=False)
            normalized_target = self._normalize_term_format(target_term, is_english=(tgt_lang == 'en'))
            
            normalized_terms.append(self._create_normalized_term(
                term,
                normalized_source,
                normalized_target
            ))
        return normalized_terms
    
    
    # Deduplication handled by Stage 4 standardization phase
    
    def _is_valid_normalization(self, original: str, normalized: str, is_english: bool = False) -> bool:
        """Validate if normalization result is valid.

        English rules enhancement:
        - Accept composite forms "singular/plural" (e.g., institution/institutions)
        - Accept common singular/plural variations (e.g., workers -> worker)
        - Relax to conservative validation based on containment, word/character overlap
        Chinese rules maintain character overlap ≥30%.
        """
        if not original or not normalized:
            return False
        
        # Exact match
        if original == normalized:
            return True
        
        # 🔥 Special rule: Structural marker normalization (Article XX, Chapter XX, etc.)
        if not is_english:
            import re
            # Check if it's structural marker normalization (original has numbers, normalized becomes XX)
            structural_pattern = re.compile(r'^第[零〇○一二三四五六七八九十百千两\dXx]+(?:之[零〇○一二三四五六七八九十百千两\dXx]+)?条(?:第[零〇○一二三四五六七八九十百千两\dXx]+(?:项|款))?$')
            chapter_pattern = re.compile(r'^第[零〇○一二三四五六七八九十百千两\dXx]+(?:章|节|目)$')
            enum_pattern = re.compile(r'^[（(][零〇○一二三四五六七八九十\dXx]+[)）]$')
            
            # If normalized is structural marker and contains XX, accept it
            if 'XX' in normalized or 'xx' in normalized or 'Xx' in normalized:
                if structural_pattern.match(normalized) or chapter_pattern.match(normalized) or enum_pattern.match(normalized):
                    # Check if original is also same type of structure
                    if structural_pattern.match(original) or chapter_pattern.match(original) or enum_pattern.match(original):
                        return True
        
        if is_english:
            orig_lower = original.lower().strip()
            norm_lower = normalized.lower().strip()
            
            # 0) Special rule: Structural marker normalization (Article XX, Section XX, etc.)
            import re
            structural_en_pattern = re.compile(r'^(article|section|chapter|paragraph|item|clause)\s+([xX]+|\d+)$', re.IGNORECASE)
            if 'xx' in norm_lower or 'XX' in normalized:
                match_norm = structural_en_pattern.match(norm_lower)
                match_orig = structural_en_pattern.match(orig_lower)
                if match_norm and match_orig:
                    # Check if types match (both are article/section, etc.)
                    if match_norm.group(1).lower() == match_orig.group(1).lower():
                        return True

            # 1) Composite form singular/plural
            if "/" in norm_lower:
                parts = [p.strip() for p in norm_lower.split("/") if p.strip()]
                if self._matches_english_number_variants(orig_lower, parts):
                    return True

            # 2) Parenthesis form contract(s)/company(ies) etc. (try to be compatible)
            for marker in ["(s)", "(es)", "(ies)"]:
                if norm_lower.replace(marker, "") == orig_lower:
                    return True
                if orig_lower.replace(marker, "") == norm_lower:
                    return True

            # 3) Original and normalized are singular/plural variants (short containment + length difference limit)
            if orig_lower in norm_lower or norm_lower in orig_lower:
                len_diff = abs(len(orig_lower) - len(norm_lower))
                if len_diff <= max(len(orig_lower), len(norm_lower)) * 0.5:
                    return True

            # 4) Direct comparison of common singular/plural variants (only process last word of phrase)
            orig_variants = self._generate_english_phrase_variants(orig_lower)
            norm_variants = self._generate_english_phrase_variants(norm_lower)
            if orig_lower in norm_variants or norm_lower in orig_variants:
                return True

            # 5) Word overlap (split by space and slash), reduce threshold to 20%
            def _tokenize(text: str) -> set:
                text = text.replace("/", " ").replace("-", " ")
                return set(filter(None, text.split()))
            orig_words = _tokenize(orig_lower)
            norm_words = _tokenize(norm_lower)
            if orig_words and norm_words:
                overlap = len(orig_words & norm_words)
                min_words = min(len(orig_words), len(norm_words))
                if overlap >= max(1, int(min_words * 0.2)):
                    return True

            # 6) Character overlap (remove spaces and hyphens), threshold 50%
            oc = set(orig_lower.replace(" ", "").replace("-", ""))
            nc = set(norm_lower.replace(" ", "").replace("-", ""))
            if oc and nc:
                overlap = len(oc & nc)
                min_chars = min(len(oc), len(nc))
                if overlap >= min_chars * 0.5:
                    return True

            return False
        else:
            # Chinese: Check character overlap (≥80%)
            orig_chars = set(original)
            norm_chars = set(normalized)
            overlap = len(orig_chars & norm_chars)
            min_chars = min(len(orig_chars), len(norm_chars))
            return overlap >= min_chars * 0.8

    def _matches_english_number_variants(self, original: str, parts: list) -> bool:
        """Check if original forms singular/plural relationship or is equal to any item in parts.
        Only perform morphological changes on last word of phrase.
        """
        if not parts:
            return False
        original_variants = self._generate_english_phrase_variants(original)
        for p in parts:
            p = p.strip()
            if not p:
                continue
            if p in original_variants:
                return True
            # 也尝试对 part 生成变体做交叉匹配
            part_variants = self._generate_english_phrase_variants(p)
            if original in part_variants:
                return True
        return False

    def _generate_english_phrase_variants(self, phrase: str) -> set:
        """Generate common singular/plural variant set for phrase (only change last word)."""
        phrase = phrase.strip()
        if not phrase:
            return {phrase}
        words = phrase.split()
        last = words[-1]
        singular = self._singularize_english_word(last)
        plural = self._pluralize_english_word(singular)
        base = " ".join(words[:-1])
        singular_phrase = (base + " " + singular).strip()
        plural_phrase = (base + " " + plural).strip()
        return {phrase, singular_phrase, plural_phrase}

    def _singularize_english_word(self, word: str) -> str:
        """Very lightweight English word lemmatization (noun, heuristic)."""
        w = word.strip().lower()
        if not w:
            return w
        irregular = {
            "men": "man",
            "women": "woman",
            "children": "child",
            "people": "person",
            "teeth": "tooth",
            "feet": "foot",
            "geese": "goose",
            "mice": "mouse",
            "indices": "index",
            "appendices": "appendix",
            "matrices": "matrix",
            "vertices": "vertex",
            "data": "datum",
        }
        if w in irregular:
            return irregular[w]
        if w.endswith("ies") and len(w) > 3:
            return w[:-3] + "y"
        # Prioritize handling es ending with ch/sh
        if w.endswith("ches") or w.endswith("shes"):
            return w[:-2]  # Remove es
        # Similar to classes/processes -> class/process
        if w.endswith("sses") or w.endswith("xes") or w.endswith("zes"):
            return w[:-2]
        # Common case: remove single s at end (avoid removing ss)
        if w.endswith("s") and not w.endswith("ss"):
            return w[:-1]
        return w

    def _pluralize_english_word(self, word: str) -> str:
        """Very lightweight English noun plural generation (heuristic)."""
        w = word.strip().lower()
        if not w:
            return w
        irregular = {
            "man": "men",
            "woman": "women",
            "child": "children",
            "person": "people",
            "tooth": "teeth",
            "foot": "feet",
            "goose": "geese",
            "mouse": "mice",
            "index": "indices",
            "appendix": "appendices",
            "matrix": "matrices",
            "vertex": "vertices",
            "datum": "data",
        }
        if w in irregular:
            return irregular[w]
        if w.endswith("y") and len(w) > 1 and w[-2] not in "aeiou":
            return w[:-1] + "ies"
        if w.endswith("s") or w.endswith("x") or w.endswith("z") or w.endswith("ch") or w.endswith("sh"):
            return w + "es"
        return w + "s"
    
    def _normalize_term_format(self, term: str, is_english: bool = True) -> str:
        """Perform format normalization on single term (do not change semantics, only normalize format)"""
        if not term:
            return term
        
        if is_english:
            # English normalization rules (very conservative, only basic cleanup)
            normalized = term.strip()
            
            # 1. Unify case (convert to lowercase, unless proper noun)
            # If entire word is uppercase, convert to lowercase
            if normalized.isupper():
                normalized = normalized.lower()
            # If mixed case, keep as is (might be proper noun)
            
            # 2. Remove extra spaces
            normalized = ' '.join(normalized.split())
            
            # 3. Normalize quotes and special characters
            normalized = normalized.replace('"', '"').replace('"', '"')
            normalized = normalized.replace(''', "'").replace(''', "'")
            
            # Note: Do not unify singular/plural!
            # Reason: mediator, mediators, mediate, mediation are different words
            # Singular/plural "selection" should be completed in normalization stage
            
            return normalized
        else:
            # Chinese normalization rules
            normalized = term.strip()
            
            # 1. Remove extra spaces
            normalized = ''.join(normalized.split())
            
            # 2. Simplify traditional to simplified (if needed)
            # TODO: Can add traditional/simplified conversion
            
            # 3. Remove redundant particles (conservative handling)
            # TODO: Can add more rules
            
            return normalized
    
    def _create_normalized_term(self, original_term: Dict[str, Any], normalized_source: str, normalized_target: str, notes: str = "") -> NormalizedTerm:
        """Create normalized term object"""
        return NormalizedTerm(
            source_term=original_term['source_term'],
            target_term=original_term['target_term'],
            normalized_source=normalized_source,
            normalized_target=normalized_target,
            confidence=original_term.get('confidence', 0.0),
            category=original_term.get('category', ''),
            source_context=original_term.get('source_context', ''),
            target_context=original_term.get('target_context', ''),
            quality_score=original_term.get('quality_score', 0.0),
            is_valid=original_term.get('is_valid', True),
            law=original_term.get('law', ''),
            domain=original_term.get('domain', ''),
            year=original_term.get('year', ''),
            entry_id=original_term.get('entry_id', ''),
            normalization_notes=notes
        )

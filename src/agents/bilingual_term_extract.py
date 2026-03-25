"""
Bilingual Term Extract Agent - Extract parallel term translations from bilingual texts
"""
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
import logging

from .base import BaseAgent, AgentConfig, AgentRunContext

logger = logging.getLogger(__name__)


@dataclass
class BilingualTermItem:
    """Bilingual term extraction result item"""
    source_term: str
    target_term: str
    confidence: float
    category: str
    source_context: str
    target_context: str


class BilingualTermExtractAgent(BaseAgent):
    """Bilingual term extraction agent"""
    
    def __init__(self, locale: str = 'zh'):
        super().__init__(AgentConfig(
            name='preprocess:bilingual-term-extract',
            role='bilingual_terminology_extractor',
            domain='preprocess',
            specialty='bilingual_term_extraction',
            quality='review',
            locale=locale
        ))

    async def execute(self, input_data: Dict[str, Any], ctx: Optional[AgentRunContext] = None) -> List[BilingualTermItem]:
        """Extract parallel term translations from bilingual texts (supports batch processing)"""
        # Check if batch mode
        text_pairs = input_data.get('text_pairs', None)
        batch_mode = input_data.get('batch_mode', False)
        # Default batch size: 3 article pairs (recommended 2-5)
        default_batch_size = input_data.get('batch_size', 3)
        
        # If text_pairs provided, use batch mode
        if text_pairs and batch_mode:
            logger.info(f"Using batch mode to process {len(text_pairs)} text pairs")
            return await self._batch_extract_terms(text_pairs, 
                                                   input_data.get('src_lang', 'zh'),
                                                   input_data.get('tgt_lang', 'en'))
        
        # Otherwise use single text pair mode
        source_text = input_data.get('source_text', '')
        target_text = input_data.get('target_text', '')
        src_lang = input_data.get('src_lang', 'zh')
        tgt_lang = input_data.get('tgt_lang', 'en')
        
        if not source_text or not target_text:
            return []
        
        # Use LLM to extract bilingual terms
        messages = [
            {
                "role": "system",
                "content": f"""你是一个专业的法律术语提取专家。请从给定的双语法律文本中提取对应的术语翻译对。

提取标准：
1. 法律概念和术语的对应翻译
2. 专业法律词汇的平行翻译
3. 具有法律意义的复合词翻译
4. 需要标准化翻译的术语对

请为每个术语对提供：
- 源语言术语
- 目标语言术语
- 置信度评分（0-1）
- 术语类别
- 源语言上下文信息
- 目标语言上下文信息

返回JSON格式：
{{
    "terms": [
        {{
            "source_term": "源语言术语",
            "target_term": "目标语言术语", 
            "confidence": 0.9,
            "category": "术语类别",
            "source_context": "源语言上下文",
            "target_context": "目标语言上下文"
        }}
    ]
}}"""
            },
            {
                "role": "user", 
                "content": f"""请从以下双语法律文本中提取术语翻译对，以json格式返回：

源语言文本（{src_lang}）：
{source_text}

目标语言文本（{tgt_lang}）：
{target_text}

请提取对应的术语翻译对，确保术语在两种语言中具有相同的法律含义。返回json格式的结果。"""
            }
        ]
        
        try:
            result = await self.call_llm_json(messages)
            terms_data = result.get('terms', [])
            
            return [
                BilingualTermItem(
                    source_term=item.get('source_term', ''),
                    target_term=item.get('target_term', ''),
                    confidence=item.get('confidence', 0.0),
                    category=item.get('category', ''),
                    source_context=item.get('source_context', ''),
                    target_context=item.get('target_context', '')
                )
                for item in terms_data
            ]
        except Exception as e:
            logger.error(f"Bilingual term extract failed: {e}")
            return []
    
    async def _batch_extract_terms(self, text_pairs: List[Dict[str, str]], src_lang: str, tgt_lang: str) -> List[BilingualTermItem]:
        """Batch extract parallel term translations from multiple bilingual text pairs"""
        if not text_pairs:
            return []
        
        # Build batch text pairs list
        text_pairs_text = "\n\n".join([
            f"=== Text Pair {i+1} ===\nSource text ({src_lang}):\n{pair.get('source_text', '')}\n\nTarget text ({tgt_lang}):\n{pair.get('target_text', '')}"
            for i, pair in enumerate(text_pairs)
        ])
        
        # Use LLM for batch term extraction
        messages = [
            {
                "role": "system",
                "content": f"""你是一个专业的法律术语提取专家。请从给定的多个双语法律文本对中批量提取对应的术语翻译对。

提取标准：
1. 法律概念和术语的对应翻译
2. 专业法律词汇的平行翻译
3. 具有法律意义的复合词翻译
4. 需要标准化翻译的术语对

请为每个术语对提供：
- 源语言术语
- 目标语言术语
- 置信度评分（0-1）
- 术语类别
- 源语言上下文信息
- 目标语言上下文信息
- 文本对索引（从0开始）

返回JSON格式（必须严格按照此格式）：
{{
    "results": [
        {{
            "text_pair_index": 0,
            "terms": [
                {{
                    "source_term": "源语言术语",
                    "target_term": "目标语言术语", 
                    "confidence": 0.9,
                    "category": "术语类别",
                    "source_context": "源语言上下文",
                    "target_context": "目标语言上下文"
                }}
            ]
        }},
        {{
            "text_pair_index": 1,
            "terms": [...]
        }}
    ]
}}"""
            },
            {
                "role": "user", 
                "content": f"""请从以下{len(text_pairs)}个双语法律文本对中批量提取术语翻译对，以json格式返回：

{text_pairs_text}

请为每个文本对提取对应的术语翻译对，确保术语在两种语言中具有相同的法律含义。严格按照上面的JSON格式返回结果。"""
            }
        ]
        
        try:
            result = await self.call_llm_json(messages)
            
            if 'error' in result:
                logger.warning(f"Batch term extraction LLM call failed: {result['error']}")
                return []
            
            if 'raw' in result:
                try:
                    import json
                    result = json.loads(result['raw'])
                except json.JSONDecodeError as e:
                    logger.warning(f"Batch term extraction LLM returned invalid JSON: {e}")
                    return []
            
            extraction_results = result.get('results', [])
            
            if not extraction_results:
                logger.warning("Batch term extraction returned no results")
                return []
            
            # Collect all extracted terms
            all_terms = []
            for extraction_result in extraction_results:
                text_pair_index = extraction_result.get('text_pair_index', -1)
                terms_data = extraction_result.get('terms', [])
                
                for item in terms_data:
                    term = BilingualTermItem(
                        source_term=item.get('source_term', ''),
                        target_term=item.get('target_term', ''),
                        confidence=item.get('confidence', 0.0),
                        category=item.get('category', ''),
                        source_context=item.get('source_context', ''),
                        target_context=item.get('target_context', '')
                    )
                    all_terms.append(term)
            
            logger.info(f"Batch term extraction completed: extracted {len(all_terms)} terms from {len(text_pairs)} text pairs")
            return all_terms
            
        except Exception as e:
            logger.error(f"Batch term extraction failed: {e}")
            return []

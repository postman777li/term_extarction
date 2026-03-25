"""
Bilingual Term Quality Check Agent - Filter and validate bilingual term alignment quality
"""
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
import logging

from .base import BaseAgent, AgentConfig, AgentRunContext

logger = logging.getLogger(__name__)


@dataclass
class QualityCheckResult:
    """Quality check result"""
    is_valid: bool
    quality_score: float
    issues: List[str]
    suggestions: List[str]


@dataclass
class FilteredBilingualTerm:
    """Filtered bilingual term"""
    source_term: str
    target_term: str
    confidence: float
    category: str
    source_context: str
    target_context: str
    quality_score: float
    is_valid: bool
    law: str = ""
    domain: str = ""
    year: str = ""
    entry_id: str = ""


class BilingualTermQualityCheckAgent(BaseAgent):
    """Bilingual term quality check agent"""
    
    def __init__(self, locale: str = 'zh'):
        super().__init__(AgentConfig(
            name='preprocess:bilingual-term-quality-check',
            role='bilingual_terminology_quality_checker',
            domain='preprocess',
            specialty='bilingual_term_quality_check',
            quality='review',
            locale=locale
        ))

    async def execute(self, input_data: Dict[str, Any], ctx: Optional[AgentRunContext] = None) -> List[FilteredBilingualTerm]:
        """Perform quality check and filtering on bilingual terms (supports batch processing)"""
        terms = input_data.get('terms', [])
        source_text = input_data.get('source_text', '')
        target_text = input_data.get('target_text', '')
        src_lang = input_data.get('src_lang', 'zh')
        tgt_lang = input_data.get('tgt_lang', 'en')
        batch_mode = input_data.get('batch_mode', True)  # Enable batch mode by default
        # Default batch size: 10 terms (recommended 8-15)
        default_batch_size = input_data.get('batch_size', 10)
        
        if not terms:
            return []
        
        # If batch mode is enabled and more than 1 term, use batch processing
        # Note: If term count exceeds batch_size, need to process in batches to avoid overly long LLM responses
        if batch_mode and len(terms) > 1:
            logger.info(f"Using batch mode to process {len(terms)} terms, batch size: {default_batch_size}")
            
            # If term count exceeds batch_size, process in batches
            if len(terms) > default_batch_size:
                all_filtered_terms = []
                for i in range(0, len(terms), default_batch_size):
                    batch_terms = terms[i:i + default_batch_size]
                    logger.info(f"Processing batch {i//default_batch_size + 1}/{(len(terms)-1)//default_batch_size + 1}: {len(batch_terms)} terms")
                    filtered_batch = await self._batch_check_quality(batch_terms, source_text, target_text, src_lang, tgt_lang)
                    all_filtered_terms.extend(filtered_batch)
                logger.info(f"Batch quality check completed: {len(terms)} -> {len(all_filtered_terms)} terms")
                return all_filtered_terms
            else:
                # Term count does not exceed batch_size, process all at once
                return await self._batch_check_quality(terms, source_text, target_text, src_lang, tgt_lang)
        
        # Otherwise use one-by-one processing
        logger.info(f"Using one-by-one mode to process {len(terms)} terms")
        filtered_terms = []
        for term in terms:
            try:
                quality_result = await self._check_term_quality(term, source_text, target_text, src_lang, tgt_lang)
                
                filtered_term = FilteredBilingualTerm(
                    source_term=term.get('source_term', ''),
                    target_term=term.get('target_term', ''),
                    confidence=term.get('confidence', 0.0),
                    category=term.get('category', ''),
                    source_context=term.get('source_context', ''),
                    target_context=term.get('target_context', ''),
                    quality_score=quality_result.quality_score,
                    is_valid=quality_result.is_valid,
                    law=term.get('law', ''),
                    domain=term.get('domain', ''),
                    year=term.get('year', ''),
                    entry_id=term.get('entry_id', '')
                )
                
                if quality_result.is_valid:
                    filtered_terms.append(filtered_term)
                else:
                    logger.info(f"Filtered out low quality term: {term.get('source_term', '')} -> {term.get('target_term', '')}")
                    logger.info(f"Quality issues: {', '.join(quality_result.issues)}")
                
            except Exception as e:
                logger.error(f"Quality check failed: {e}")
                continue
        
        logger.info(f"Quality check completed: {len(terms)} -> {len(filtered_terms)} terms")
        return filtered_terms
    
    async def _batch_check_quality(self, terms: List[Dict[str, Any]], source_text: str, target_text: str, src_lang: str, tgt_lang: str) -> List[FilteredBilingualTerm]:
        """Batch check quality of multiple terms"""
        # Build terms list text
        terms_text = "\n".join([
            f"{i+1}. Source term: {term.get('source_term', '')} | Target term: {term.get('target_term', '')} | Confidence: {term.get('confidence', 0.0)}"
            for i, term in enumerate(terms)
        ])
        
        # Use LLM for batch quality check
        messages = [
            {
                "role": "system",
                "content": f"""你是一个专业的法律术语质量检验专家。请批量评估给定的双语术语对齐对的质量。

评估标准：
1. 语义一致性：源语言和目标语言术语是否表达相同的法律概念
2. 术语准确性：翻译是否准确、专业
3. 法律相关性：术语是否具有法律意义
4. 完整性：术语是否完整，不是片段
5. 一致性：术语在上下文中的使用是否一致

请为每个术语对提供：
- 是否有效（true/false）
- 质量评分（0-1）
- 发现的问题列表
- 改进建议列表

返回JSON格式（必须严格按照此格式）：
{{
    "results": [
        {{
            "index": 0,
            "is_valid": true,
            "quality_score": 0.9,
            "issues": [],
            "suggestions": []
        }},
        {{
            "index": 1,
            "is_valid": false,
            "quality_score": 0.3,
            "issues": ["语义不一致"],
            "suggestions": ["需要重新翻译"]
        }}
    ]
}}"""
            },
            {
                "role": "user",
                "content": f"""请批量评估以下双语术语对齐对的质量，以json格式返回：

术语列表（共{len(terms)}个）：
{terms_text}

上下文：
源语言文本（{src_lang}）：{source_text[:500]}...
目标语言文本（{tgt_lang}）：{target_text[:500]}...

请评估这些术语对齐对的质量，并严格按照上面的JSON格式返回评估结果。每个术语都必须有对应的评估结果。"""
            }
        ]
        
        try:
            result = await self.call_llm_json(messages)
            
            if 'error' in result:
                logger.warning(f"Batch quality check LLM call failed: {result['error']}")
                return []
            
            if 'raw' in result:
                try:
                    import json
                    result = json.loads(result['raw'])
                except json.JSONDecodeError as e:
                    logger.warning(f"Batch quality check LLM returned invalid JSON: {e}")
                    return []
            
            quality_results = result.get('results', [])
            
            if not quality_results:
                logger.warning("Batch quality check returned no results")
                return []
            
            # Create filtered terms list
            filtered_terms = []
            for i, term in enumerate(terms):
                # Find corresponding quality check result
                quality_result = next((r for r in quality_results if r.get('index') == i), None)
                if not quality_result:
                    logger.warning(f"Term {i} has no corresponding quality check result, skipping")
                    continue
                
                is_valid = quality_result.get('is_valid', False)
                quality_score = quality_result.get('quality_score', 0.0)
                
                filtered_term = FilteredBilingualTerm(
                    source_term=term.get('source_term', ''),
                    target_term=term.get('target_term', ''),
                    confidence=term.get('confidence', 0.0),
                    category=term.get('category', ''),
                    source_context=term.get('source_context', ''),
                    target_context=term.get('target_context', ''),
                    quality_score=quality_score,
                    is_valid=is_valid,
                    law=term.get('law', ''),
                    domain=term.get('domain', ''),
                    year=term.get('year', ''),
                    entry_id=term.get('entry_id', '')
                )
                
                if is_valid:
                    filtered_terms.append(filtered_term)
                else:
                    logger.info(f"Filtered out low quality term: {term.get('source_term', '')} -> {term.get('target_term', '')}")
                    logger.info(f"Quality issues: {', '.join(quality_result.get('issues', []))}")
            
            logger.info(f"Batch quality check completed: {len(terms)} -> {len(filtered_terms)} terms")
            return filtered_terms
            
        except Exception as e:
            logger.error(f"Batch quality check failed: {e}")
            return []
    
    async def _check_term_quality(self, term: Dict[str, Any], source_text: str, target_text: str, src_lang: str, tgt_lang: str) -> QualityCheckResult:
        """Check quality of a single term"""
        source_term = term.get('source_term', '')
        target_term = term.get('target_term', '')
        confidence = term.get('confidence', 0.0)
        
        # Use LLM for quality check
        messages = [
            {
                "role": "system",
                "content": f"""你是一个专业的法律术语质量检验专家。请评估给定的双语术语对齐对的质量。

评估标准：
1. 语义一致性：源语言和目标语言术语是否表达相同的法律概念
2. 术语准确性：翻译是否准确、专业
3. 法律相关性：术语是否具有法律意义
4. 完整性：术语是否完整，不是片段
5. 一致性：术语在上下文中的使用是否一致

请为每个术语对提供：
- 是否有效（true/false）
- 质量评分（0-1）
- 发现的问题
- 改进建议

返回JSON格式：
{{
    "is_valid": true/false,
    "quality_score": 0.9,
    "issues": ["问题1", "问题2"],
    "suggestions": ["建议1", "建议2"]
}}"""
            },
            {
                "role": "user",
                "content": f"""请评估以下双语术语对齐对的质量，以json格式返回：

源语言术语（{src_lang}）：{source_term}
目标语言术语（{tgt_lang}）：{target_term}
置信度：{confidence}

上下文：
源语言文本：{source_text}
目标语言文本：{target_text}

请评估这个术语对齐对的质量，并以json格式提供详细的评估结果。"""
            }
        ]
        
        try:
            result = await self.call_llm_json(messages)
            
            return QualityCheckResult(
                is_valid=result.get('is_valid', False),
                quality_score=result.get('quality_score', 0.0),
                issues=result.get('issues', []),
                suggestions=result.get('suggestions', [])
            )
        except Exception as e:
            logger.error(f"Quality check LLM call failed: {e}")
            # Return default low quality result
            return QualityCheckResult(
                is_valid=False,
                quality_score=0.0,
                issues=["Quality check failed"],
                suggestions=["Needs manual review"]
            )

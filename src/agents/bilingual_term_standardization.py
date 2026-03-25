"""
Bilingual Term Standardization Agent - Deduplication, sorting, cleaning (pure logic processing, no LLM calls)
"""
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
from collections import defaultdict
import logging

from .base import BaseAgent, AgentConfig, AgentRunContext

logger = logging.getLogger(__name__)


@dataclass
class StandardizedTerm:
    """Standardized term"""
    source_term: str
    target_term: str
    category: str
    confidence: float
    quality_score: float
    law: str
    domain: str
    year: str
    entry_id: str
    source_context: str
    target_context: str
    combined_score: float  # Combined score
    occurrence_count: int  # Occurrence count


class BilingualTermStandardizationAgent(BaseAgent):
    """Bilingual term standardization agent (pure logic processing)"""
    
    def __init__(self, locale: str = 'zh'):
        super().__init__(AgentConfig(
            name='preprocess:bilingual-term-standardization',
            role='bilingual_terminology_standardization',
            domain='preprocess',
            specialty='bilingual_term_standardization_cleanup',
            quality='review',
            locale=locale
        ))
    
    async def execute(self, input_data: Dict[str, Any], ctx: Optional[AgentRunContext] = None) -> List[Dict[str, Any]]:
        """Execute term standardization (pure logic, no LLM calls)"""
        terms = input_data.get('terms', [])
        max_targets_per_source = input_data.get('max_targets_per_source', 3)  # Max 3 target_terms per source_term
        confidence_weight = input_data.get('confidence_weight', 0.4)  # Confidence weight
        quality_weight = input_data.get('quality_weight', 0.6)  # Quality score weight
        
        if not terms:
            return []
        
        logger.info(f"Starting standardization processing: {len(terms)} terms")
        logger.info(f"Configuration: max {max_targets_per_source} target_terms per source_term")
        logger.info(f"Score weights: confidence={confidence_weight}, quality={quality_weight}")
        
        # Step 1: Calculate combined scores
        terms_with_score = self._calculate_combined_scores(terms, confidence_weight, quality_weight)
        logger.info(f"Calculated combined scores")
        
        # Step 2: Fix invalid normalized fields
        cleaned_terms = self._clean_normalized_fields(terms_with_score)
        logger.info(f"Cleaned invalid normalized fields")
        
        # Step 3: Deduplicate by normalized terms, select best target_term
        deduplicated = self._deduplicate_by_normalized(cleaned_terms)
        logger.info(f"After normalization deduplication: {len(deduplicated)} terms")
        
        # Step 4: Group by source_term, keep max N different target_terms per group
        final_terms = self._limit_targets_per_source(deduplicated, max_targets_per_source)
        logger.info(f"After limiting max {max_targets_per_source} targets per source: {len(final_terms)} terms")
        
        # Step 5: Convert to final output format
        output_terms = self._format_output(final_terms)
        
        # Step 6: Sort by combined score
        output_terms.sort(key=lambda x: (
            x['source_term'],
            -x['combined_score'],
            -x['confidence'],
            -x['quality_score']
        ))
        
        logger.info(f"Standardization completed: final output {len(output_terms)} terms")
        
        return output_terms
    
    def _calculate_combined_scores(self, terms: List[Dict[str, Any]], conf_weight: float, qual_weight: float) -> List[Dict[str, Any]]:
        """Calculate combined score = confidence * conf_weight + quality_score * qual_weight"""
        for term in terms:
            confidence = term.get('confidence', 0.0)
            quality = term.get('quality_score', 0.0)
            combined = confidence * conf_weight + quality * qual_weight
            term['combined_score'] = combined
        return terms
    
    def _clean_normalized_fields(self, terms: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Clean invalid normalized fields"""
        cleaned = []
        
        for term in terms:
            # Validate and fix normalized_source
            source_term = term.get('source_term', '')
            normalized_source = term.get('normalized_source', source_term)
            
            if not self._is_valid_normalization(source_term, normalized_source, is_english=False):
                logger.warning(f"⚠️ Invalid normalization: '{source_term}' -> '{normalized_source}', using original term")
                normalized_source = source_term
            
            # Validate and fix normalized_target
            target_term = term.get('target_term', '')
            normalized_target = term.get('normalized_target', target_term)
            
            if not self._is_valid_normalization(target_term, normalized_target, is_english=True):
                logger.warning(f"⚠️ Invalid normalization: '{target_term}' -> '{normalized_target}', using original term")
                normalized_target = target_term
            
            # Update term with validated values
            term['normalized_source'] = normalized_source
            term['normalized_target'] = normalized_target
            
            cleaned.append(term)
        
        return cleaned
    
    def _is_valid_normalization(self, original: str, normalized: str, is_english: bool = False) -> bool:
        """Check if normalization is valid"""
        if not original or not normalized:
            return False
        
        if original == normalized:
            return True
        
        if is_english:
            # English special rules
            orig_lower = original.lower().strip()
            norm_lower = normalized.lower().strip()
            
            # Rule 1: Allow adding parenthesis markers (s), (es), (ies), etc.
            if norm_lower.replace('(s)', '').replace('(es)', '').replace('(ies)', '') == orig_lower:
                return True
            if orig_lower.replace('(s)', '').replace('(es)', '').replace('(ies)', '') == norm_lower:
                return True
            
            # Rule 2: Allow singular/plural variations (direct containment)
            # e.g., accomplice <-> accomplices, mediator <-> mediators
            if orig_lower in norm_lower or norm_lower in orig_lower:
                # Ensure not completely unrelated words (length difference cannot be too large)
                len_diff = abs(len(orig_lower) - len(norm_lower))
                if len_diff <= max(len(orig_lower), len(norm_lower)) * 0.5:
                    return True
            
            # Rule 3: Check word overlap (relaxed to 20%)
            orig_words = set(orig_lower.split())
            norm_words = set(norm_lower.split())
            if orig_words and norm_words:
                overlap = len(orig_words & norm_words)
                min_words = min(len(orig_words), len(norm_words))
                if overlap >= min_words * 0.2:  # Reduced from 30% to 20%
                    return True
            
            # Rule 4: Check character overlap (for word form changes, e.g., mediate -> mediation)
            orig_chars = set(orig_lower.replace(' ', '').replace('-', ''))
            norm_chars = set(norm_lower.replace(' ', '').replace('-', ''))
            if orig_chars and norm_chars:
                overlap = len(orig_chars & norm_chars)
                min_chars = min(len(orig_chars), len(norm_chars))
                if overlap >= min_chars * 0.5:  # 50% character overlap
                    return True
            
            return False
        else:
            # Chinese: Check character overlap (maintain 30%)
            orig_chars = set(original)
            norm_chars = set(normalized)
            overlap = len(orig_chars & norm_chars)
            min_chars = min(len(orig_chars), len(norm_chars))
            return overlap >= min_chars * 0.3
    
    def _deduplicate_by_normalized(self, terms: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Deduplicate by normalized term pairs and intelligently merge singular/plural variants
        """
        # Step 1: Group by exact normalized_source and normalized_target
        exact_groups = defaultdict(list)
        
        for term in terms:
            key = (
                term.get('normalized_source', ''),
                term.get('normalized_target', '')
            )
            exact_groups[key].append(term)
        
        # Step 2: Select best one for each group
        result = []
        for key, group_terms in exact_groups.items():
            # Sort by combined score
            group_terms.sort(key=lambda x: -x['combined_score'])
            best_term = group_terms[0]
            
            # Record occurrence count and merge entry_ids
            best_term['occurrence_count'] = len(group_terms)
            all_entry_ids = set()
            for t in group_terms:
                entry_id = str(t.get('entry_id', ''))
                if entry_id:
                    all_entry_ids.update(entry_id.split(','))
            best_term['merged_entry_ids'] = ','.join(sorted(filter(None, all_entry_ids)))
            
            result.append(best_term)
        
        logger.info(f"Exact deduplication: {len(terms)} -> {len(result)} (removed {len(terms) - len(result)} exact duplicates)")
        
        # Step 3: Merge singular and composite forms of target under same source (e.g., "trade union" and "trade union/trade unions")
        merged_result = self._merge_singular_with_composite_targets(result)
        if len(merged_result) != len(result):
            logger.info(f"After merging singular with composite forms: {len(result)} -> {len(merged_result)}")
        
        return merged_result

    def _merge_singular_with_composite_targets(self, terms: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Within same normalized_source, merge target in singular form with corresponding
        composite form ("singular/plural"), keeping composite form and selecting version with higher combined score.
        """
        if not terms:
            return terms
        
        # Group by normalized_source
        from collections import defaultdict as _dd
        source_groups = _dd(list)
        for t in terms:
            source_key = t.get('normalized_source', t.get('source_term', ''))
            source_groups[source_key].append(t)
        
        merged_terms: List[Dict[str, Any]] = []
        
        for source_key, group in source_groups.items():
            # 1) For each composite target (containing '/'), select the one with highest combined score by its parts (lowercase, trimmed, normalized spaces)
            parts_to_best_composite: Dict[tuple, Dict[str, Any]] = {}
            for item in group:
                target_val = item.get('normalized_target', item.get('target_term', ''))
                normalized_target_val = ' '.join(target_val.lower().split())
                if '/' in normalized_target_val:
                    parts = tuple(p.strip() for p in normalized_target_val.split('/') if p.strip())
                    prev = parts_to_best_composite.get(parts)
                    if prev is None or item.get('combined_score', 0.0) > prev.get('combined_score', 0.0):
                        parts_to_best_composite[parts] = item
            
            # 2) Merge: if there's a singular target that's part of a composite form, merge singular into composite
            to_drop: set = set()
            for item in group:
                target_val = item.get('normalized_target', item.get('target_term', ''))
                normalized_target_val = ' '.join(target_val.lower().split())
                if '/' not in normalized_target_val:
                    for parts, best_comp in parts_to_best_composite.items():
                        if normalized_target_val in parts:
                            # Merge this singular item into composite item
                            best_comp['occurrence_count'] = best_comp.get('occurrence_count', 1) + item.get('occurrence_count', 1)
                            # Merge entry ids
                            eid_a = str(best_comp.get('merged_entry_ids', best_comp.get('entry_id', '')))
                            eid_b = str(item.get('merged_entry_ids', item.get('entry_id', '')))
                            ids = set(map(str.strip, filter(None, eid_a.split(','))))
                            ids.update(map(str.strip, filter(None, eid_b.split(','))))
                            best_comp['merged_entry_ids'] = ','.join(sorted(filter(None, ids)))
                            to_drop.add(id(item))
                            break
            
            # 3) For multiple composite forms with same parts, keep the one with highest combined score, merge others into it
            for parts, best_comp in parts_to_best_composite.items():
                for item in group:
                    if id(item) == id(best_comp):
                        continue
                    target_val = item.get('normalized_target', item.get('target_term', ''))
                    normalized_target_val = ' '.join(target_val.lower().split())
                    if '/' in normalized_target_val:
                        item_parts = tuple(p.strip() for p in normalized_target_val.split('/') if p.strip())
                        if item_parts == parts:
                            # Merge composite items with same parts
                            best_comp['occurrence_count'] = best_comp.get('occurrence_count', 1) + item.get('occurrence_count', 1)
                            eid_a = str(best_comp.get('merged_entry_ids', best_comp.get('entry_id', '')))
                            eid_b = str(item.get('merged_entry_ids', item.get('entry_id', '')))
                            ids = set(map(str.strip, filter(None, eid_a.split(','))))
                            ids.update(map(str.strip, filter(None, eid_b.split(','))))
                            best_comp['merged_entry_ids'] = ','.join(sorted(filter(None, ids)))
                            to_drop.add(id(item))
            
            # 4) Output items to keep in this group
            for item in group:
                if id(item) in to_drop:
                    continue
                merged_terms.append(item)
        
        return merged_terms
    
    def _limit_targets_per_source(self, terms: List[Dict[str, Any]], max_targets: int) -> List[Dict[str, Any]]:
        """
        Limit each source_term to keep at most N different target_terms
        Select top N by combined score
        """
        # Group by source_term
        source_groups = defaultdict(list)
        
        for term in terms:
            source = term.get('normalized_source', term.get('source_term', ''))
            source_groups[source].append(term)
        
        result = []
        for source, group_terms in source_groups.items():
            # Deduplicate by target_term (select best version for each target)
            target_groups = defaultdict(list)
            for term in group_terms:
                target = term.get('normalized_target', term.get('target_term', ''))
                target_groups[target].append(term)
            
            # Select best version for each target
            best_per_target = []
            for target, target_terms in target_groups.items():
                target_terms.sort(key=lambda x: -x['combined_score'])
                best_per_target.append(target_terms[0])
            
            # Sort by combined score, keep top N
            best_per_target.sort(key=lambda x: -x['combined_score'])
            top_n = best_per_target[:max_targets]
            
            if len(best_per_target) > max_targets:
                logger.debug(f"source_term '{source}' has {len(best_per_target)} targets, keeping top {max_targets}")
            
            result.extend(top_n)
        
        logger.info(f"Limit max {max_targets} targets per source: {len(terms)} -> {len(result)}")
        
        return result
    
    def _format_output(self, terms: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Format to final output format (use normalized terms as primary terms, original terms as backup)"""
        output = []
        
        for term in terms:
            # Use normalized terms as primary source_term and target_term
            normalized_source = term.get('normalized_source', term.get('source_term', ''))
            normalized_target = term.get('normalized_target', term.get('target_term', ''))
            original_source = term.get('source_term', '')
            original_target = term.get('target_term', '')
            
            output_term = {
                'source_term': normalized_source,
                'target_term': normalized_target,
                'original_source_term': original_source,
                'original_target_term': original_target,
                'category': term.get('category', ''),
                'confidence': round(term.get('confidence', 0.0), 2),
                'quality_score': round(term.get('quality_score', 0.0), 2),
                'combined_score': round(term.get('combined_score', 0.0), 2),
                'law': term.get('law', ''),
                'domain': term.get('domain', ''),
                'year': term.get('year', ''),
                'entry_id': term.get('merged_entry_ids', term.get('entry_id', '')),
                'source_context': term.get('source_context', ''),
                'target_context': term.get('target_context', ''),
                'occurrence_count': term.get('occurrence_count', 1)
            }
            output.append(output_term)
        
        return output

 
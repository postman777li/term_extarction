"""
Agent base class - Python version
"""
from abc import ABC, abstractmethod
from typing import Dict, List, Any, Optional, Union
from dataclasses import dataclass
import asyncio
import json
import os
import logging
from contextlib import suppress

with suppress(ImportError):
    # Priority: relative import (within package)
    from lib.llm_client import get_llm_client  # type: ignore
with suppress(ImportError):
    # Fallback: absolute import (running from backend directory)
    from src.lib.llm_client import get_llm_client  # type: ignore

logger = logging.getLogger(__name__)


@dataclass
class AgentRunContext:
    """Agent runtime context"""
    project_id: Optional[str] = None
    user_id: Optional[str] = None
    locale: Optional[str] = None


@dataclass
class AgentConfig:
    """Agent configuration"""
    name: str
    role: str = 'professional_assistant'
    domain: str = 'general'
    source_language: str = 'auto'
    target_language: str = 'zh'
    specialty: str = 'general'
    quality: str = 'review'  # 'draft' | 'review' | 'final'
    formality: str = 'neutral'  # 'informal' | 'neutral' | 'formal'
    locale: str = 'zh'


class BaseAgent(ABC):
    """Agent base class"""
    
    def __init__(self, config: Union[AgentConfig, str]):
        if isinstance(config, str):
            # Backward compatibility
            self.config = AgentConfig(
                name=config,
                role='professional_assistant',
                domain='general',
                source_language='auto',
                target_language='zh',
                specialty='general',
                quality='review',
                formality='neutral',
                locale='zh'
            )
        else:
            self.config = config
        
        self.name = self.config.name
        self.role = self.config.role
        self.domain = self.config.domain
        self.source_language = self.config.source_language
        self.target_language = self.config.target_language
        self.specialty = self.config.specialty
        self.quality = self.config.quality
        self.formality = self.config.formality
        self.locale = self.config.locale
        # Allow model override at Agent layer: priority read from environment variable OPENAI_API_MODEL
        self.model: Optional[str] = os.getenv("OPENAI_API_MODEL") or None
    
    @abstractmethod
    async def execute(self, input_data: Any, ctx: Optional[AgentRunContext] = None) -> Any:
        """Execute agent logic"""
        pass
    
    async def run(self, input_data: Any, ctx: Optional[AgentRunContext] = None) -> Any:
        """Run agent"""
        return await self.execute(input_data, ctx)
    
    # LLM call methods (for subclass use)
    async def call_llm_json(self, messages: List[Dict[str, str]], max_tokens: Optional[int] = None) -> Any:
        """Call LLM to get JSON response (supports timeout and retry)"""
        logger.info(f"Calling LLM(JSON) with {len(messages)} messages | agent={self.name}")
        try:
            client = get_llm_client()  # type: ignore
            result = await client.chat(
                messages=messages,
                model=self.model,
                temperature=0.2,
                response_format="json_object",
                max_tokens=max_tokens,
            )
            content = result.get("content", "")
            if not content:
                logger.warning("LLM returned empty content")
                return {"error": "empty_response"}
            
            try:
                parsed_json = json.loads(content)
                logger.info(f"LLM JSON parsing successful, returned {len(parsed_json) if isinstance(parsed_json, dict) else 'unknown'} fields")
                return parsed_json
            except json.JSONDecodeError as e:
                logger.warning(f"LLM returned content is not valid JSON: {e}")
                logger.debug(f"Raw content: {content[:200]}...")
                # Return raw text, let upper layer decide
                return {"raw": content}
                
        except Exception as error:
            logger.error(f"LLM(JSON) call failed: {error}")
            return {"error": str(error)}
    
    async def call_llm_text(self, messages: List[Dict[str, str]], max_tokens: Optional[int] = None) -> str:
        """Call LLM to get text response (supports timeout and retry)"""
        logger.info(f"Calling LLM(Text) with {len(messages)} messages | agent={self.name}")
        try:
            client = get_llm_client()  # type: ignore
            result = await client.chat(
                messages=messages,
                model=self.model,
                temperature=0.2,
                max_tokens=max_tokens,
            )
            content = result.get("content", "") or ""
            logger.info(f"LLM text response successful, length: {len(content)} characters")
            return content
        except Exception as error:
            logger.error(f"LLM(Text) call failed: {error}")
            return ""
    
    # Prompt building methods
    async def build_prompt(self, output_format: str = 'text', constraints: Optional[List[str]] = None) -> str:
        """Build system prompt"""
        # Get i18n text
        i18n = await self._get_i18n()
        
        # Build base prompt
        prompt = i18n.get_system_prompt('base', {'role': self.role})
        
        # Add domain info
        if self.domain != 'general':
            prompt += i18n.get_system_prompt('domain', {'domain': self.domain})
        
        # Add language pair info
        if self.source_language != 'auto' or self.target_language != 'zh':
            prompt += i18n.get_system_prompt('language_pair', {
                'source_language': self.source_language,
                'target_language': self.target_language
            })
        
        # Add quality level
        prompt += i18n.get_system_prompt('quality_requirement', {'quality': self.quality})
        
        # Add formality
        prompt += i18n.get_system_prompt('style', {'formality': self.formality})
        
        # Add output format
        if output_format == 'json':
            prompt += i18n.get_system_prompt('json_output')
        else:
            prompt += i18n.get_system_prompt('text_output')
        
        # Add constraints
        if constraints:
            prompt += f"\n{i18n.get_system_prompt('requirements')}\n"
            for i, constraint in enumerate(constraints, 1):
                prompt += f"{i}) {constraint}\n"
        
        return prompt
    
    async def build_user_preference(self, preference: Optional[str] = None) -> str:
        """Build user preference"""
        if not preference or not preference.strip():
            return ''
        
        i18n = await self._get_i18n()
        return i18n.get_user_prompt('preference', {'preference': preference.strip()})
    
    async def build_glossary(self, glossary: Optional[List[Dict[str, str]]] = None, max_items: int = 200) -> str:
        """Build glossary"""
        if not glossary:
            return ''
        
        glossary_list = glossary[:max_items]
        if not glossary_list:
            return ''
        
        i18n = await self._get_i18n()
        entries = '\n'.join([f"{item['term']} => {item['translation']}" for item in glossary_list])
        return i18n.get_user_prompt('glossary', {'entries': entries})
    
    def build_messages(self, system_content: str, user_content: str) -> List[Dict[str, str]]:
        """Build message list"""
        return [
            {'role': 'system', 'content': system_content},
            {'role': 'user', 'content': user_content}
        ]
    
    async def _get_i18n(self):
        """Get i18n object"""
        # TODO: Implement i18n
        return MockI18n()


class MockI18n:
    """Mock i18n object"""
    
    def get_system_prompt(self, key: str, params: Dict[str, str] = None) -> str:
        """Get system prompt"""
        prompts = {
            'base': f"You are a professional {params.get('role', 'assistant')}.",
            'domain': f"Your specialty domain is {params.get('domain', 'general')}.",
            'language_pair': f"You need to handle translation from {params.get('source_language', 'source language')} to {params.get('target_language', 'target language')}.",
            'quality_requirement': f"Please ensure output quality reaches {params.get('quality', 'standard')} level.",
            'style': f"Please use {params.get('formality', 'formal')} tone.",
            'json_output': "Please output results in JSON format.",
            'text_output': "Please output results in text format.",
            'requirements': "Please follow these requirements:"
        }
        return prompts.get(key, "")
    
    def get_user_prompt(self, key: str, params: Dict[str, str] = None) -> str:
        """Get user prompt"""
        prompts = {
            'preference': f"User preference: {params.get('preference', '')}",
            'glossary': f"Glossary:\n{params.get('entries', '')}"
        }
        return prompts.get(key, "")

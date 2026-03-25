"""
OpenAI LLM client wrapper - uses AsyncOpenAI for high concurrency

Environment variables (loaded by application layer at startup):
- OPENAI_API_KEY: API key
- OPENAI_BASE_URL: Optional, custom Base URL (e.g., compatible endpoints)
- OPENAI_API_MODEL: Default model name (used when model not explicitly specified in call)
- LLM_TIMEOUT: Timeout in seconds, default 300
- LLM_MAX_RETRIES: Maximum retry attempts, default 3
- LLM_MAX_CONCURRENT: Maximum concurrent requests, default 10

Available methods:
- async chat(messages, model, temperature, response_format)
- async translate(text, src_lang, tgt_lang, model, style, temperature)
"""
import os
import logging
import asyncio
from typing import List, Dict, Optional

try:
    # openai v1.x SDK - async version
    from openai import AsyncOpenAI
    _OPENAI_AVAILABLE = True
except Exception as _e:  # pragma: no cover
    _OPENAI_AVAILABLE = False


logger = logging.getLogger(__name__)


class OpenAILLM:
    """OpenAI LLM async wrapper - supports high concurrency"""

    def __init__(self, api_key: Optional[str] = None):
        if not _OPENAI_AVAILABLE:
            raise RuntimeError("openai package not installed, please add openai dependency in requirements.txt")

        self.api_key = api_key or os.getenv("OPENAI_API_KEY", "")
        if not self.api_key:
            logger.warning("OPENAI_API_KEY not set, calls will fail")

        # Support custom Base URL and default model
        self.base_url: Optional[str] = os.getenv("OPENAI_BASE_URL") or None
        self.model: str = os.getenv("OPENAI_API_MODEL", "gpt-4o-mini")
        
        # Timeout and retry configuration
        self.timeout: int = int(os.getenv("LLM_TIMEOUT", "300"))
        self.max_retries: int = int(os.getenv("LLM_MAX_RETRIES", "3"))
        self.retry_delay: float = float(os.getenv("LLM_RETRY_DELAY", "1.0"))
        
        # Concurrency control
        max_concurrent = int(os.getenv("LLM_MAX_CONCURRENT", "10"))
        self.semaphore = asyncio.Semaphore(max_concurrent)

        # Create async client
        if self.base_url:
            self.client = AsyncOpenAI(
                api_key=self.api_key, 
                base_url=self.base_url,
                timeout=float(self.timeout)
            )
        else:
            self.client = AsyncOpenAI(
                api_key=self.api_key,
                timeout=float(self.timeout)
            )

    async def chat(
        self,
        messages: List[Dict[str, str]],
        model: Optional[str] = None,
        temperature: float = 0.2,
        response_format: Optional[str] = None,
        max_tokens: Optional[int] = None,
    ) -> Dict:
        """Async chat interface. messages format: [{'role':'system','content':'...'}, {'role':'user','content':'...'}]"""
        params: Dict = {
            "model": model or self.model,
            "messages": messages,
            "temperature": temperature,
        }
        if max_tokens is not None:
            params["max_tokens"] = max_tokens
        if response_format == "json_object":
            params["response_format"] = {"type": "json_object"}

        # Use semaphore to control concurrency
        async with self.semaphore:
            # Retry mechanism
            last_error = None
            for attempt in range(self.max_retries):
                try:
                    logger.info(f"LLM request attempt {attempt + 1}/{self.max_retries}")
                    
                    # Use asyncio.wait_for for timeout
                    result = await asyncio.wait_for(
                        self._make_request(params),
                        timeout=self.timeout
                    )
                    
                    choice = result.choices[0]
                    content = choice.message.content or ""
                    return {
                        "id": result.id,
                        "model": result.model,
                        "content": content,
                        "finish_reason": choice.finish_reason,
                        "usage": getattr(result, "usage", None).__dict__ if getattr(result, "usage", None) else None,
                    }
                    
                except asyncio.TimeoutError:
                    last_error = f"Request timeout (attempt {attempt + 1}/{self.max_retries})"
                    logger.warning(last_error)
                    if attempt < self.max_retries - 1:
                        delay = self.retry_delay * (2 ** attempt)  # Exponential backoff
                        logger.info(f"Waiting {delay} seconds before retry...")
                        await asyncio.sleep(delay)
                    else:
                        raise Exception(last_error)
                        
                except Exception as e:
                    # Handle other errors (including API errors, network errors, etc.)
                    last_error = f"Request failed (attempt {attempt + 1}/{self.max_retries}): {str(e)}"
                    logger.warning(last_error)
                    
                    # Retry for 429 (rate limit) and 5xx errors
                    should_retry = False
                    if hasattr(e, 'status_code'):
                        if e.status_code in [429, 500, 502, 503, 504]:
                            should_retry = True
                    elif "rate limit" in str(e).lower() or "timeout" in str(e).lower():
                        should_retry = True
                    
                    if should_retry and attempt < self.max_retries - 1:
                        delay = self.retry_delay * (2 ** attempt)  # Exponential backoff
                        logger.info(f"Waiting {delay} seconds before retry...")
                        await asyncio.sleep(delay)
                    else:
                        if attempt >= self.max_retries - 1:
                            raise Exception(last_error)
                        else:
                            raise Exception(last_error)
            
            # If all retries failed
            raise Exception(f"All retries failed, last error: {last_error}")
    
    async def _make_request(self, params: Dict):
        """Execute actual API request (async)"""
        return await self.client.chat.completions.create(**params)

    async def translate(
        self,
        text: str,
        src_lang: str,
        tgt_lang: str,
        model: Optional[str] = None,
        style: str = "neutral",
        temperature: float = 0.2,
        max_tokens: Optional[int] = None,
    ) -> str:
        """Simple translation wrapper (async)"""
        system_prompt = (
            f"You are a professional legal translator. Translate from {src_lang} to {tgt_lang}. "
            f"Keep {style} tone, preserve legal terminology and accuracy."
        )
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": text},
        ]
        # Use explicitly passed model or default self.model
        result = await self.chat(messages, model=(model or self.model), temperature=temperature, max_tokens=max_tokens)
        return result["content"]


# Convenience factory
_global_client: Optional[OpenAILLM] = None


def get_llm_client() -> OpenAILLM:
    global _global_client
    if _global_client is None:
        _global_client = OpenAILLM()
    return _global_client



from openai import OpenAI
from utils.utils import encode_image_data_url
import json
import io
from PIL import Image
import torch
#from .apikeys import OPENROUTER_API_KEY
import httpx
import time
import tiktoken
import requests
from utils.log import logger

SEED = 2026
OPENROUTER_API_KEY = "<YOUR_API_KEY>"  # Set your OpenRouter API key here 


MODELS = {
    "qwen2_5_vl": {
        "model": "qwen/qwen2.5-vl-72b-instruct",
        "base_url": "https://openrouter.ai/api/v1"
    },
    "llama4_maverick": {
        "model": "meta-llama/llama-4-maverick",
        "base_url": "https://openrouter.ai/api/v1"
    },
    "llama4_scout": {
        "model": "meta-llama/llama-4-scout",
        "base_url": "https://openrouter.ai/api/v1"
    },
    "claude_opus_4_1": {
        "model": "anthropic/claude-opus-4.1",
        "base_url": "https://openrouter.ai/api/v1"
    },
    "gpt4o": {
        "model": "openai/gpt-4o",
        "base_url": "https://openrouter.ai/api/v1"
    },
    "gpt5": {
        "model": "openai/gpt-5",
        "base_url": "https://openrouter.ai/api/v1"
    },
    # "glm4_5v": {
    #     "model": "z-ai/glm-4.5v",
    #     "base_url": "https://openrouter.ai/api/v1"
    # },
    "ernie4_5_vl_424b_a47b": {
        "model": "baidu/ernie-4.5-vl-424b-a47b",
        "base_url": "https://openrouter.ai/api/v1"
    },
    "nova_pro_v1": {
        "model": "amazon/nova-pro-v1",
        "base_url": "https://openrouter.ai/api/v1"
    },
    "grok4": {
        "model": "x-ai/grok-4",
        "base_url": "https://openrouter.ai/api/v1"
    },
    # "gemini2_5_pro": {
    #     "model": "gemini-2.5-pro",
    #     "base_url": "https://api.apiduke.com/v1",
    # },
    "gemini2_5_pro": {
        "model": "google/gemini-2.5-pro",
        "base_url": "https://openrouter.ai/api/v1"
    }
}

def count_message_tokens(messages, model="openai/gpt-4o"):
    """
    Estimate the number of tokens for the input messages, with separate counts for text and images.

    - 'text' type content -> counted as text tokens
    - 'image_url' type:
        * If it's a base64 data URL -> counted as image tokens
        * If it's a regular URL -> not counted
    - Other cases are ignored

    Parameters:
        messages: The structure returned by message_formatter (list of dict)
        model: Model name (default openai/gpt-4o), used to select the tokenizer

    Returns:
        (text_tokens, image_tokens)
    """

     # Use cl100k_base for an approximate estimation
    enc = tiktoken.get_encoding("cl100k_base")

    text_segments = []
    image_segments = []

    for m in messages:
        content = m.get("content")
        if isinstance(content, str):
            text_segments.append(content)
        elif isinstance(content, list):
            for part in content:
                if part.get("type") == "text":
                    text_segments.append(part.get("text", ""))
                elif part.get("type") == "image_url":
                    url = part.get("image_url", {}).get("url", "")
                    if url.startswith("data:"):
                        image_segments.append(url)

    text_tokens = len(enc.encode("\n".join(text_segments))) if text_segments else 0
    image_tokens = len(enc.encode("\n".join(image_segments))) if image_segments else 0

    return text_tokens, image_tokens

def message_formatter(prompt, texts_imgs, img_max_width, model=None):
    """
    Formats the input prompt and texts_imgs into a specified JSON data structure.

    Parameters:
    - prompt: A string representing the content of the system message.
    - texts_imgs: A list in the format [content, ...], where content is either a PIL.Image or a string.
    - img_max_width: An integer representing the maximum width of the image, used for resizing. Images larger than this may be compressed.

    Returns:
    - The formatted JSON data structure for subsequent calls.
    """
    user_content = []
    for c in texts_imgs:
        if isinstance(c, Image.Image):
            # PIL.Image -> convert to base64
            user_content.append({
                "type": "image_url",
                "image_url": {
                    "url": f"data:image/png;base64,{encode_image_data_url(c, max_width=img_max_width)}"
                }
            })
        elif isinstance(c, str):
            if c.startswith("http://") or c.startswith("https://"):
                # String URL -> directly use as image link
                user_content.append({
                    "type": "image_url",
                    "image_url": {"url": c}
                })
            else:
                # Other strings -> treat as plain text
                user_content.append({
                    "type": "text",
                    "text": c
                })
        else:
            raise ValueError(f"Unsupported content type: {type(c)}")

    
    return [
        {
            "role": "system", #if model != MODELS["claude_opus_4_1"]['model'] else "user",
            "content": [
                {
                    'type': 'text',
                    'text': prompt
                }
            ],
        },
        {
            "role": "user",
            "content": user_content,
        },
    ]


class GPT:
    def __init__(self,
                 model="openai/gpt-4o-2024-11-20",
                 base_url="https://openrouter.ai/api/v1",
                 api_key=None,
                 max_tokens=4000,
                 temperature=0,
                 seed=SEED,
                 request_timeout=120,
                 max_retries=3,
                 retry_delay=2,
                 img_max_width=1024,
                 best_provider=False):
        self.model = model
        self.base_url = base_url
        self.api_key = api_key
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.seed = seed
        self.request_timeout = request_timeout
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.img_max_width = img_max_width
        self.provider = None
        if best_provider:
            self.model_info = get_best_provider(self.model)
            logger.info(f"[openrouter] Model info: {self.model_info}")
            self.provider = self.model_info.get("provider", None) if self.model_info else None

    def __call__(self, prompt, texts_imgs=None):
        if texts_imgs is None:
            texts_imgs = []
        
        messages = message_formatter(prompt, texts_imgs, self.img_max_width, model=self.model)
        text_tokens, image_tokens = count_message_tokens(messages, self.model)
        logger.debug(f"[openrouter] Message tokens - text: {text_tokens}, image: {image_tokens}")
        
        # provider_context_length = self.model_info.get("context_length", None) if self.model_info else None
        # if not self.max_tokens and provider_context_length:
        #     tokens_remain = provider_context_length - text_tokens - image_tokens
        #     self.max_tokens = None if tokens_remain <= 0 else tokens_remain
        #     logger.debug(f"[openrouter] Set max_tokens to {self.max_tokens}")   
            
        # test
        #self.max_tokens = None
        
        return gpt(
            messages = messages,
            temperature=self.temperature,
            seed=self.seed,
            request_timeout=self.request_timeout,
            max_tokens=self.max_tokens,
            model=self.model,
            base_url=self.base_url,
            max_retries=self.max_retries,
            retry_delay=self.retry_delay,
            provider = self.provider
        )
        
def get_best_provider(model_id: str):
    """
    Query OpenRouter model information and return the provider with the largest context.
    """
    url = "https://openrouter.ai/api/v1/models"
    headers = {"Authorization": f"Bearer {OPENROUTER_API_KEY}"}
    resp = requests.get(url, headers=headers)
    resp.raise_for_status()

    models = resp.json().get("data", [])
    for m in models:
        if m["id"] == model_id:
            providers = []
            # Some models only show top_provider
            if "top_provider" in m and m["top_provider"]:
                providers.append(("top_provider", m["top_provider"]))
            # Some models list more providers
            if "providers" in m:
                for name, info in m["providers"].items():
                    providers.append((name, info))

            if not providers:
                return None

            # Find the one with the largest context_length
            best = max(
                providers,
                key=lambda x: x[1].get("context_length", 0)
            )
            name, info = best
            return {
                "model": model_id,
                "provider": name,
                "context_length": info.get("context_length"),
                "max_completion_tokens": info.get("max_completion_tokens")
            }
    return None

def gpt(messages, temperature=0, seed=0, request_timeout=120,
        max_tokens=None, model="openai/gpt-4o-2024-11-20", base_url = "https://openrouter.ai/api/v1", api_key=OPENROUTER_API_KEY,
        max_retries=3, retry_delay=2, provider=None, stream=True ):
    '''
    texts_imgs, a list composed of text or PIL.Image
    Example:
    texts_imgs = ["some text", Image.open("some_image.png")]
    '''
    client = OpenAI(
        base_url=base_url,
        api_key=api_key,
    )

    #print(json.dumps(messages, indent=2, ensure_ascii=False))
    last_err = None
    for attempt in range(1, max_retries + 1):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
                top_p=1,
                seed=seed,
                timeout=request_timeout,
                **({"extra_headers": {"X-OpenRouter-Provider": provider}} if provider else {}),     
                **({"max_tokens": max_tokens} if max_tokens is not None else {}), 
                stream=stream 
            )
            
            if not stream:
                choice = resp.choices[0]
                return choice.message.content
            else:
                collected_chunks = []
                for chunk in resp:
                    if chunk.choices[0].delta.content:
                        collected_chunks.append(chunk.choices[0].delta.content)
                return "".join(collected_chunks)
        
        except json.JSONDecodeError as e:
            logger.exception("Failed to parse JSON from response: %s", e)
            # e.doc may contain the fragment that triggered the parsing error (not necessarily the full HTTP response)
            bad_fragment = getattr(e, "doc", None)
            if bad_fragment:
                logger.error("Bad JSON fragment: %s", bad_fragment[:1000])
            raise

        except (httpx.ConnectError, httpx.ReadError, httpx.WriteError,
                httpx.RemoteProtocolError) as e:
            last_err = e
            if attempt < max_retries:
                logger.error(f"[openrouter] Connection error, retrying {attempt}/{max_retries} in {retry_delay}s: {e}")
                time.sleep(retry_delay)
                continue
            else:
                raise RuntimeError(f"Content generation failed after {max_retries} retries: {e}") from e

        except Exception as e:
            # Other errors (non-connection related), do not retry, just raise
            raise RuntimeError(f"Content generation failed: {e}") from e

    # If the loop finishes without success
    raise RuntimeError(f"Content generation failed after {max_retries} retries: {last_err}")
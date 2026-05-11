import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"
from tqdm import tqdm
import litellm
import time
from tiktoken import encoding_for_model
import numpy as np
from openai import AzureOpenAI
import json
import hashlib
import threading
from dataclasses import dataclass

_cache_dir = os.path.join(os.path.dirname(__file__), '..', '..', '.llm_cache')
os.makedirs(_cache_dir, exist_ok=True)
_cache_lock = threading.Lock()

_verbose = False
_use_cache = True
_save_to_cache = True

def set_verbose(verbose: bool):
    global _verbose
    _verbose = verbose

def set_use_cache(use_cache: bool):
    global _use_cache
    _use_cache = use_cache

def set_save_to_cache(save_to_cache: bool):
    global _save_to_cache
    _save_to_cache = save_to_cache


def _cache_key(model, messages):
    data = json.dumps({"model": model, "messages": messages}, sort_keys=True, default=lambda o: o.model_dump() if hasattr(o, 'model_dump') else str(o))
    return hashlib.sha256(data.encode()).hexdigest()


def _cache_get(key):
    path = os.path.join(_cache_dir, f"{key}.json")
    if not os.path.exists(path):
        return None
    try:
        with open(path, 'r') as f:
            return litellm.ModelResponse(**json.load(f))
    except Exception as e:
        if _verbose:
            print(f"[_cache_get] failed to load {key[:12]}…: {type(e).__name__}", flush=True)
        return None


def _cache_set(key, response):
    path = os.path.join(_cache_dir, f"{key}.json")
    with _cache_lock:
        with open(path, 'w') as f:
            json.dump(response.model_dump(), f)


def reset_llm_cache():
    """Remove cached LLM responses (.json files in the cache dir).

    Embedding caches (emb_*.npy) are left untouched.
    """
    if not os.path.isdir(_cache_dir):
        return
    with _cache_lock:
        for fname in os.listdir(_cache_dir):
            if fname.endswith('.json'):
                try:
                    os.remove(os.path.join(_cache_dir, fname))
                except OSError as e:
                    if _verbose:
                        print(f"[reset_llm_cache] failed to remove {fname}: {e}", flush=True)


class BudgetExceededError(RuntimeError):
    pass


class Budget:
    def __init__(self, limit: float | None):
        self.limit = limit
        self.spent = 0.0

    def charge(self, amount: float):
        self.spent += amount
        if self.limit is not None and self.spent > self.limit:
            raise BudgetExceededError(
                f"Run cost ${self.spent:.4f} exceeded budget ${self.limit:.4f}"
            )

    def usage(self):
        return {'limit': self.limit, 'spent': self.spent}


def _cost_per_token_safe(model: str, prompt_tokens: int, completion_tokens: int):
    try:
        prompt_cost, completion_cost = litellm.cost_per_token(
            model=model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )
        return prompt_cost + completion_cost
    except Exception as e:
        if _verbose:
            print(f"[cost lookup] failed for {model}: {type(e).__name__}", flush=True)
        return 0.0


class LLMModel:
    def __init__(self, name: str, budget: Budget | None = None, verbose: bool = False):
        self.name = name
        self.budget = budget
        self.verbose = verbose
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        self.total_cost = 0.0
        self.cache_hits = 0
        self.cache_misses = 0

    def forward(self, messages, batch_size=50, **forward_params_dict):
        verbose = self.verbose
        forward_params_dict['model'] = self.name

        cached_responses = {}
        uncached_indices = []
        for i, msg in enumerate(messages):
            if _use_cache:
                key = _cache_key(self.name, msg)
                cached = _cache_get(key)
                if cached is not None:
                    cached_responses[i] = cached
                    self.cache_hits += 1
                    continue
            self.cache_misses += 1
            uncached_indices.append(i)

        if verbose and (cached_responses or uncached_indices):
            print(
                f"[LLMModel.forward] cache: {len(cached_responses)} hit / "
                f"{len(uncached_indices)} miss out of {len(messages)} message(s)",
                flush=True,
            )

        all_responses = [None] * len(messages)
        for i, resp in cached_responses.items():
            all_responses[i] = resp

        if uncached_indices:
            uncached_messages = [messages[i] for i in uncached_indices]
            show_progress = verbose and len(uncached_messages) > batch_size

            for batch_start in tqdm(range(0, len(uncached_messages), batch_size), disable=not show_progress):
                batch_messages = uncached_messages[batch_start:batch_start + batch_size]
                batch_orig_indices = uncached_indices[batch_start:batch_start + batch_size]

                timeout_retries = 0
                processed = None
                while True:
                    try:
                        if verbose:
                            print(f"[LLMModel.forward] sending batch of {len(batch_messages)} to {self.name}", flush=True)
                        api_t0 = time.time()
                        results = litellm.batch_completion(
                            messages=batch_messages,
                            **forward_params_dict
                        )
                        api_dt = time.time() - api_t0
                        if verbose:
                            print(f"[LLMModel.forward] batch returned in {api_dt:.2f}s", flush=True)
                        processed = []
                        for j, result in enumerate(results):
                            if isinstance(result, litellm.ContentPolicyViolationError):
                                if verbose:
                                    print(f"[LLMModel.forward] content-policy violation on item {j}", flush=True)
                                processed.append(None)
                            elif isinstance(result, Exception):
                                if verbose:
                                    print(f"[LLMModel.forward] item {j} raised: {type(result).__name__}", flush=True)
                                processed.append(None)
                            else:
                                processed.append(result)
                        break
                    except litellm.RateLimitError:
                        if verbose:
                            print("[LLMModel.forward] rate-limited, retrying in 5s", flush=True)
                        time.sleep(5)
                    except litellm.Timeout:
                        timeout_retries += 1
                        if timeout_retries < 3:
                            if verbose:
                                print(f"[LLMModel.forward] timeout (attempt {timeout_retries}/3), retrying in 2s", flush=True)
                            time.sleep(2)
                        else:
                            if verbose:
                                print("[LLMModel.forward] timeout after 3 retries, giving up on batch", flush=True)
                            processed = [None] * len(batch_messages)
                            break
                    except Exception as e:
                        if verbose:
                            print(f"[LLMModel.forward] batch_completion error: {type(e).__name__}", flush=True)
                        processed = [None] * len(batch_messages)
                        break

                batch_cost = 0.0
                for j, orig_idx in enumerate(batch_orig_indices):
                    result = processed[j]
                    all_responses[orig_idx] = result
                    if result is not None and (_use_cache or _save_to_cache):
                        key = _cache_key(self.name, messages[orig_idx])
                        _cache_set(key, result)
                    try:
                        prompt_tokens = 0
                        completion_tokens = 0
                        if hasattr(result, 'usage') and result.usage:
                            if 'prompt_tokens' in result.usage:
                                prompt_tokens = result.usage['prompt_tokens']
                                self.total_prompt_tokens += prompt_tokens
                            if 'completion_tokens' in result.usage:
                                completion_tokens = result.usage['completion_tokens']
                                self.total_completion_tokens += completion_tokens
                        if prompt_tokens or completion_tokens:
                            cost = _cost_per_token_safe(self.name, prompt_tokens, completion_tokens)
                            self.total_cost += cost
                            batch_cost += cost
                            if self.budget is not None:
                                self.budget.charge(cost)
                    except BudgetExceededError:
                        if verbose:
                            print(
                                f"[LLMModel.forward] budget exceeded after response {j+1}/{len(batch_orig_indices)} "
                                f"in this batch (batch cost so far ${batch_cost:.4f}, total spent ${self.total_cost:.4f})",
                                flush=True,
                            )
                        raise
                    except Exception as e:
                        if verbose:
                            print(f"[LLMModel.forward] usage-accounting error: {type(e).__name__}", flush=True)
                if verbose:
                    print(
                        f"[LLMModel.forward] batch cost ${batch_cost:.4f}; total spent ${self.total_cost:.4f}",
                        flush=True,
                    )

        return all_responses

    def usage(self):
        return {
            'model': self.name,
            'total_prompt_tokens': self.total_prompt_tokens,
            'total_completion_tokens': self.total_completion_tokens,
            'total_tokens': self.total_prompt_tokens + self.total_completion_tokens,
            'total_cost': self.total_cost,
            'cache_hits': self.cache_hits,
            'cache_misses': self.cache_misses,
        }


def get_bool_log_prob(res, logprobs=None):
    if logprobs is None:
        output=False
        if 'yes' in res.lower() and 'no' not in res.lower():
            output=True
        return output

    true_prob = 0
    false_prob = 0
    for toplogprob in logprobs[0].top_logprobs:
        if toplogprob.token == 'Yes':
            true_prob = np.exp(toplogprob.logprob)
        if toplogprob.token == 'No':
            false_prob = np.exp(toplogprob.logprob)
    if true_prob == 0 and false_prob == 0:
        return False, 0
    norm = true_prob+false_prob
    true_prob = true_prob/norm
    false_prob = false_prob/norm
    if true_prob>false_prob:
        return True, true_prob
    return False, false_prob

def get_bool_log_probs_batch(responses):
    all_res= []
    all_prob= []
    for response in responses:
        if not hasattr(response, 'choices') or  response is None:
            res = False
            prob = 0.5

        try:
            out = response.choices[0].message.content
            logprobs = response.choices[0].logprobs.content
            res, prob = get_bool_log_prob(out, logprobs)
        except Exception as e:
            if _verbose:
                print(f"[get_bool_log_probs_batch] error parsing response: {type(e).__name__}", flush=True)
            res, prob = False, 0.5
        all_res.append(res)
        all_prob.append(prob)
    return all_res, all_prob


def _embedding_cache_key(model, text):
    data = json.dumps({"model": model, "text": text}, sort_keys=True)
    return hashlib.sha256(data.encode()).hexdigest()


def _embedding_cache_get(key):
    path = os.path.join(_cache_dir, f"emb_{key}.npy")
    if os.path.exists(path):
        return np.load(path)
    return None


def _embedding_cache_set(key, embedding):
    path = os.path.join(_cache_dir, f"emb_{key}.npy")
    with _cache_lock:
        np.save(path, embedding)


_local_models = {}


class EmbeddingModel:
    def __init__(self, name: str = "azure", budget: Budget | None = None, verbose: bool = False):
        self.name = name
        self.budget = budget
        self.verbose = verbose
        self.total_tokens = 0
        self.total_cost = 0.0

    def embed(self, texts, batch_size=128):
        verbose = self.verbose
        if isinstance(texts, str):
            texts = [texts]

        cached_embeddings = {}
        uncached_indices = []
        for i, text in enumerate(texts):
            if _use_cache:
                key = _embedding_cache_key(self.name, text)
                cached = _embedding_cache_get(key)
                if cached is not None:
                    cached_embeddings[i] = cached
                    continue
            uncached_indices.append(i)

        if verbose:
            print(
                f"[EmbeddingModel.embed] {len(texts)} texts, {len(uncached_indices)} uncached",
                flush=True,
            )

        if not uncached_indices:
            return np.stack([cached_embeddings[i] for i in range(len(texts))])

        uncached_texts = [texts[i] for i in uncached_indices]
        if self.name == "azure":
            new_embeddings = self._embed_azure(uncached_texts, batch_size)
        else:
            new_embeddings = self._embed_local(uncached_texts, batch_size)

        for j, idx in enumerate(uncached_indices):
            emb = new_embeddings[j]
            if _use_cache or _save_to_cache:
                key = _embedding_cache_key(self.name, texts[idx])
                _embedding_cache_set(key, emb)
            cached_embeddings[idx] = emb

        return np.stack([cached_embeddings[i] for i in range(len(texts))])

    def _embed_azure(self, texts, batch_size):
        verbose = self.verbose
        tokenizer = encoding_for_model("text-embedding-3-large")
        trunked_texts = []
        for text in texts:
            tokens = tokenizer.encode(text)
            trunked_text = tokenizer.decode(tokens[:8192])
            trunked_texts.append(trunked_text)

        client = AzureOpenAI(
            api_key=os.environ["AZURE_API_KEY"],
            api_version=os.environ["AZURE_API_VERSION"],
            azure_endpoint=os.environ["AZURE_API_BASE"],
        )

        all_embeddings = []
        for i in tqdm(range(0, len(trunked_texts), batch_size), desc="Fetching embeddings (Azure)"):
            batch = trunked_texts[i:i + batch_size]
            if verbose:
                print(
                    f"[EmbeddingModel._embed_azure] sending batch of {len(batch)}",
                    flush=True,
                )
            api_t0 = time.time()
            response = client.embeddings.create(
                input=batch,
                model="text-embedding-3-large",
                timeout=30,
            )
            api_dt = time.time() - api_t0
            if verbose:
                print(
                    f"[EmbeddingModel._embed_azure] batch returned in {api_dt:.2f}s",
                    flush=True,
                )
            try:
                tokens = 0
                if response.usage and getattr(response.usage, 'total_tokens', None) is not None:
                    tokens = response.usage.total_tokens
                elif response.usage and getattr(response.usage, 'prompt_tokens', None) is not None:
                    tokens = response.usage.prompt_tokens
                if tokens:
                    self.total_tokens += tokens
                    cost = _cost_per_token_safe('text-embedding-3-large', tokens, 0)
                    self.total_cost += cost
                    if self.budget is not None:
                        self.budget.charge(cost)
                if verbose:
                    print(
                        f"[EmbeddingModel._embed_azure] batch tokens={tokens}, "
                        f"total spent ${self.total_cost:.4f}",
                        flush=True,
                    )
            except BudgetExceededError:
                if verbose:
                    print(
                        f"[EmbeddingModel._embed_azure] budget exceeded after this batch "
                        f"(total spent ${self.total_cost:.4f})",
                        flush=True,
                    )
                raise
            except Exception as e:
                if verbose:
                    print(f"[EmbeddingModel._embed_azure] usage-accounting error: {type(e).__name__}", flush=True)
            all_embeddings.extend([np.array(item.embedding) for item in response.data])
        return np.stack(all_embeddings)

    def _embed_local(self, texts, batch_size):
        from sentence_transformers import SentenceTransformer

        if self.name not in _local_models:
            if _verbose:
                print(f"Loading local embedding model: {self.name}")
            _local_models[self.name] = SentenceTransformer(self.name)
        model = _local_models[self.name]

        all_embeddings = []
        for i in tqdm(range(0, len(texts), batch_size), desc="Fetching embeddings (local)"):
            batch = texts[i:i + batch_size]
            embs = model.encode(batch, show_progress_bar=False)
            all_embeddings.append(embs)
        return np.vstack(all_embeddings)

    def usage(self):
        return {
            'model': self.name,
            'total_tokens': self.total_tokens,
            'total_cost': self.total_cost,
        }


@dataclass
class Models:
    reasoning: LLMModel
    extraction: LLMModel
    embedding: EmbeddingModel
    budget: Budget | None = None

    def usage(self):
        return {
            'reasoning': self.reasoning.usage(),
            'extraction': self.extraction.usage(),
            'embedding': self.embedding.usage(),
            'budget': self.budget.usage() if self.budget is not None else None,
        }


def pairwise_cosine_similarity(left_batch, right_batch):
    numerators = np.sum(left_batch * right_batch, axis=1)
    left_norms = np.linalg.norm(left_batch, axis=1)
    right_norms = np.linalg.norm(right_batch, axis=1)
    denominators = left_norms * right_norms
    return numerators / denominators

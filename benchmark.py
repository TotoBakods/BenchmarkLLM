import asyncio
import time
import json
import argparse
import statistics
import aiohttp
from typing import List, Dict, Any, Optional
from tqdm.asyncio import tqdm
from tabulate import tabulate
import os
from dotenv import load_dotenv

# Load environment variables from .env
load_dotenv()

try:
    import tiktoken
    HAS_TIKTOKEN = True
except ImportError:
    HAS_TIKTOKEN = False

# --- Configuration from Environment ---
API_BASE = os.getenv("LLM_API_BASE", "http://192.168.1.30:1234/v1").rstrip("/")
DEFAULT_URL = f"{API_BASE}/chat/completions"
DEFAULT_MODEL = os.getenv("LLM_MODEL", "default")
DEFAULT_PROMPT = os.getenv("LLM_PROMPT", "Write a long story about a robot exploring a deserted city.")
DEFAULT_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "512"))
DEFAULT_CONCURRENCY = [int(x) for x in os.getenv("CONCURRENCY_LEVELS", "1,2,4,8,16").split(",")]
DEFAULT_REQUESTS_PER_LEVEL = int(os.getenv("REQUESTS_PER_LEVEL", "10"))

class BenchmarkResult:
    def __init__(self, concurrency: int):
        self.concurrency = concurrency
        self.ttfts: List[float] = []
        self.tpss: List[float] = []
        self.itls: List[float] = [] # Inter-token latency
        self.durations: List[float] = []
        self.total_tokens: List[int] = []
        self.errors: int = 0

    def add(self, result: Dict[str, Any]):
        if result.get("error"):
            self.errors += 1
            return
        
        self.ttfts.append(result["ttft"])
        self.tpss.append(result["tps"])
        if result.get("itl"):
            self.itls.append(result["itl"])
        self.durations.append(result["total_duration"])
        self.total_tokens.append(result["total_tokens"])

    def get_summary(self):
        if not self.ttfts:
            return [self.concurrency, 0, "N/A", "N/A", "N/A", "N/A", self.errors]
        
        return [
            self.concurrency,
            len(self.ttfts),
            f"{statistics.mean(self.ttfts):.3f}",
            f"{statistics.mean(self.tpss):.2f}",
            f"{statistics.mean(self.itls) * 1000:.1f}" if self.itls else "N/A",
            f"{statistics.mean(self.durations):.2f}",
            self.errors
        ]

def count_tokens(text: str, model: str) -> int:
    if HAS_TIKTOKEN:
        try:
            encoding = tiktoken.encoding_for_model(model)
        except KeyError:
            encoding = tiktoken.get_encoding("cl100k_base")
        return len(encoding.encode(text))
    else:
        # Fallback to rough estimation (4 chars per token)
        return len(text) // 4 + 1

async def send_request(
    session: aiohttp.ClientSession, 
    semaphore: asyncio.Semaphore, 
    url: str, 
    model: str, 
    prompt: str, 
    max_tokens: int
) -> Dict[str, Any]:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "stream": True
    }

    async with semaphore:
        start_time = time.perf_counter()
        ttft = None
        full_content = ""
        token_timestamps = []
        
        try:
            async with session.post(url, json=payload) as response:
                if response.status != 200:
                    text = await response.text()
                    return {"error": f"Status {response.status}: {text}"}

                async for line in response.content:
                    line = line.decode("utf-8").strip()
                    if not line or line == "data: [DONE]":
                        continue
                    
                    if line.startswith("data: "):
                        current_time = time.perf_counter()
                        if ttft is None:
                            ttft = current_time - start_time
                        
                        try:
                            data = json.loads(line[6:])
                            content = data["choices"][0].get("delta", {}).get("content", "")
                            if content:
                                full_content += content
                                token_timestamps.append(current_time)
                        except json.JSONDecodeError:
                            continue

                end_time = time.perf_counter()
                total_duration = end_time - start_time
                
                # Calculate actual tokens
                tokens = count_tokens(full_content, model)
                
                # Calculate Inter-Token Latency (ITL)
                itl = None
                if len(token_timestamps) > 1:
                    # Average time between chunks (as a proxy for tokens if chunks are small)
                    intervals = [token_timestamps[i] - token_timestamps[i-1] for i in range(1, len(token_timestamps))]
                    itl = statistics.mean(intervals) if intervals else None

                return {
                    "ttft": ttft,
                    "total_duration": total_duration,
                    "total_tokens": tokens,
                    "tps": tokens / (total_duration - (ttft or 0)) if tokens > 0 and ttft and total_duration > ttft else 0,
                    "itl": itl,
                    "error": None
                }
        except Exception as e:
            return {"error": str(e)}

async def main():
    parser = argparse.ArgumentParser(description="LLM Concurrency Benchmark")
    parser.parse_args() # For now just placeholder, let's keep it simple or implement args
    
    # Configuration from .env
    url = DEFAULT_URL
    model = DEFAULT_MODEL
    prompt = DEFAULT_PROMPT
    max_tokens = DEFAULT_MAX_TOKENS
    concurrency_levels = DEFAULT_CONCURRENCY
    requests_per_level = DEFAULT_REQUESTS_PER_LEVEL

    print(f"Target: {url}")
    print(f"Model: {model}")
    print(f"Max Tokens: {max_tokens}")
    print(f"Tiktoken Available: {HAS_TIKTOKEN}")
    print("-" * 50)

    summaries = []

    async with aiohttp.ClientSession() as session:
        for level in concurrency_levels:
            print(f"\nBenchmarking concurrency={level}...")
            semaphore = asyncio.Semaphore(level)
            result_tracker = BenchmarkResult(level)
            
            tasks = [send_request(session, semaphore, url, model, prompt, max_tokens) for _ in range(requests_per_level)]
            
            for f in tqdm(asyncio.as_completed(tasks), total=len(tasks)):
                res = await f
                result_tracker.add(res)
            
            summaries.append(result_tracker.get_summary())

    headers = ["Concurrency", "Success", "Avg TTFT (s)", "Avg TPS", "Avg ITL (ms)", "Avg Latency (s)", "Errors"]
    print("\n" + "="*80)
    print("FINAL BENCHMARK RESULTS")
    print("="*80)
    print(tabulate(summaries, headers=headers, tablefmt="grid"))
    print("="*80)

if __name__ == "__main__":
    asyncio.run(main())

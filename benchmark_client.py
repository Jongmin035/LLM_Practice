import asyncio
import time
from openai import AsyncOpenAI

client = AsyncOpenAI(base_url="http://127.0.0.1:8080/v1", api_key="local-not-needed")


def extract_delta_text(delta) -> str:
    if delta is None:
        return ""
    parts = []
    content = getattr(delta, "content", None)
    reasoning = getattr(delta, "reasoning_content", None)
    if reasoning is None:
        reasoning = getattr(delta, "reasoning", None)
    if reasoning:
        parts.append(reasoning)
    if content:
        parts.append(content)
    return "".join(parts)


async def single_request(req_id: int, model_name: str, prompt: str, max_tokens: int = 80) -> dict:
    t_start = time.perf_counter()
    t_first_token = None
    chunks = 0
    completion_tokens = None

    stream = await client.chat.completions.create(
        model=model_name,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=max_tokens,
        temperature=0.2,
        stream=True,
        stream_options={"include_usage": True},
    )

    async for chunk in stream:
        if getattr(chunk, "usage", None) is not None:
            completion_tokens = getattr(chunk.usage, "completion_tokens", completion_tokens)

        if chunk.choices:
            delta = chunk.choices[0].delta
            text = extract_delta_text(delta)
            if text:
                now = time.perf_counter()
                if t_first_token is None:
                    t_first_token = now
                chunks += 1

    t_end = time.perf_counter()
    ttft = (t_first_token - t_start) if t_first_token is not None else (t_end - t_start)
    decode_time = max(t_end - (t_first_token or t_end), 1e-6)
    units = completion_tokens if completion_tokens is not None else chunks

    return {
        "req_id": req_id,
        "ttft_s": ttft,
        "total_s": t_end - t_start,
        "chunks": chunks,
        "tokens": completion_tokens,
        "units_per_s": units / decode_time,
    }


async def run_concurrency_level(model_name: str, concurrency: int):
    prompts = [
        f"Give a concise 2-sentence explanation of concept #{i + 1}: KV cache in transformer inference."
        for i in range(concurrency)
    ]
    batch_start = time.perf_counter()
    results = await asyncio.gather(
        *(single_request(i, model_name, p) for i, p in enumerate(prompts))
    )
    wall_s = time.perf_counter() - batch_start

    avg_ttft = sum(r["ttft_s"] for r in results) / len(results)
    max_ttft = max(r["ttft_s"] for r in results)
    total_chunks = sum(r["chunks"] for r in results)
    token_counts = [r["tokens"] for r in results if r["tokens"] is not None]
    total_tokens = sum(token_counts) if token_counts else None

    if total_tokens is not None:
        agg_rate = total_tokens / max(wall_s, 1e-6)
        rate_label = f"Aggregate Rate={agg_rate:5.1f} tok/s (total_tok={total_tokens})"
    else:
        agg_rate = total_chunks / max(wall_s, 1e-6)
        rate_label = f"Aggregate Rate={agg_rate:5.1f} chunks/s (total_chunks={total_chunks})"

    print(
        f"Concurrency={concurrency:2d} | Wall={wall_s:6.2f}s | "
        f"Avg TTFT={avg_ttft:5.2f}s | Max TTFT={max_ttft:5.2f}s | {rate_label}"
    )


async def main():
    models = await client.models.list()
    model_ids = [m.id for m in models.data]
    print("Available models:", model_ids)
    model_name = model_ids[0] if model_ids else "ggml-org/Qwen3.5-0.8B-GGUF"

    for c in (1, 4, 8):
        await run_concurrency_level(model_name, c)


if __name__ == "__main__":
    asyncio.run(main())
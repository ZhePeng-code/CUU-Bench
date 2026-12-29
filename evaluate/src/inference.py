# -*- coding: utf-8 -*-
"""vLLM 批量多模态推理。"""
from __future__ import annotations

import time
from pathlib import Path

from data_loader import build_messages, image_abs_path


def run_inference(llm, lora_request, samples: list[dict], media_root: Path, cfg: dict, logger=None) -> dict:
    """对全部样本执行推理，返回 {raw_outputs, inference_times, summary}。

    inference_time 按 batch 级墙钟时间均摊到 batch 内每个样本（batch 内并发执行），
    batch 级真实耗时同时记录在 summary.batch_timings 中。
    """
    from vllm import SamplingParams

    inf = cfg["inference"]
    batch_size = int(inf.get("batch_size", 64))
    sp_kwargs = dict(
        temperature=float(inf.get("temperature", 0.0)),
        top_p=float(inf.get("top_p", 1.0)),
        max_tokens=int(inf.get("max_tokens", 64)),
        seed=int(inf.get("seed", 0)),
    )
    sampling_params = SamplingParams(**sp_kwargs)
    enable_thinking = bool(inf.get("enable_thinking", False))

    all_messages = []
    for s in samples:
        img = image_abs_path(s, media_root)
        if not img.exists():
            raise FileNotFoundError(f"图像不存在: {img} (sample_id={s.get('sample_id')})")
        all_messages.append(build_messages(s, img, cfg))

    raw_outputs: list[str] = []
    inference_times: list[float] = []
    batch_timings = []
    total_start = time.perf_counter()

    for start in range(0, len(all_messages), batch_size):
        batch = all_messages[start : start + batch_size]
        t0 = time.perf_counter()
        chat_kwargs = {"chat_template_kwargs": {"enable_thinking": enable_thinking}}
        if lora_request is not None:
            chat_kwargs["lora_request"] = lora_request
        outputs = llm.chat(batch, sampling_params=sampling_params, use_tqdm=False, **chat_kwargs)
        elapsed = time.perf_counter() - t0
        per_sample = elapsed / max(len(batch), 1)
        for out in outputs:
            raw_outputs.append(out.outputs[0].text if out.outputs else "")
            inference_times.append(per_sample)
        batch_timings.append(
            {"batch_index": len(batch_timings), "start": start, "size": len(batch), "elapsed_sec": elapsed}
        )
        if logger:
            logger.info(
                "batch %d: samples %d-%d, %.2fs (%.3fs/sample)",
                len(batch_timings) - 1,
                start,
                start + len(batch) - 1,
                elapsed,
                per_sample,
            )

    total_elapsed = time.perf_counter() - total_start
    summary = {
        "n_samples": len(samples),
        "batch_size": batch_size,
        "sampling_params": sp_kwargs,
        "enable_thinking": enable_thinking,
        "total_inference_time_sec": total_elapsed,
        "avg_inference_time_sec_per_sample": total_elapsed / max(len(samples), 1),
        "batch_timings": batch_timings,
    }
    return {"raw_outputs": raw_outputs, "inference_times": inference_times, "summary": summary}

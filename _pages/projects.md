---
title: "Projects"
permalink: /projects/
author_profile: true
---

## [jev](https://github.com/syt-nju/jev)

An engineering, evaluation, and post-training toolkit for System One / Jev-like decision models (such as [Kev](https://github.com/jaredpalmer/kev) and [AutoJev](https://github.com/denis-pplx/autojev)).

- Built a task evaluation suite (`bench/`), general-capability regression guardrails (`train/geneval.py`), and pre-registered cross-question transfer benchmarks on Chinese datasets (`train/cjtransfer.py`).
- Adapted Kev's autoresearch workflow into a lightweight fine-tuning comparison protocol (`protocols/query_cls.md`) with fixed budgets, single-temperature calibration constraints, and record-clustered paired bootstrap tests.
- Implemented a `vLLM-Kunlun` serving plugin with an external FP32 `PointerHead`, FastAPI gateway, and concurrency benchmarking scripts for Kunlunxin P800 (`deploy/p800_vllm/`).

## [my_cursor](https://github.com/syt-nju/my_cursor)

My reusable agent workflow repository shared across Cursor and Claude Code (commands, skills, rules, and hooks under a unified `.agent/` source of truth).

- **[blog-to-html](https://github.com/syt-nju/my_cursor/blob/main/.agent/commands/blog-to-html.md)**: the command that generates every standalone interactive HTML breakdown on my [Visual Reading](/visual-reading/) page.
- **[experiment-comparison](https://github.com/syt-nju/my_cursor/tree/main/.agent/skills/experiment-comparison)**: an agent skill inspired by Kev's autoresearch discipline, enforcing per-task experiment protocols, tunable whitelists, confound checks, and single-read test evaluation.

## [Slay2Agent](https://github.com/syt-nju/Slay2Agent)

A train-free agent framework that drives a cloud LLM to autonomously play *Slay the Spire 2* through the STS2MCP REST API—no screen reading and no local model training. Strategy knowledge accumulates across runs via a three-layer memory system (in-context history, a read-only skill library, and an oracle) updated offline from full game traces.

## [myTorch](https://github.com/syt-nju/myTorch)

A compact NumPy-based neural network framework reproducing a streamlined PyTorch-like workflow: operator overloading for automatic computation-graph construction, backpropagation graph lifecycle management, and clean reusable abstractions.

## Open Source Contributions

Early upstream contributions submitted and merged in 2025:

- **`verl`** — [[recipe] fix: checkpoint in last step might be ignored to save in dapo](https://github.com/verl-project/verl/pull/3034) *(Merged Aug 2025)*: fixed a step-semantics bug in the DAPO trainer that caused the final checkpoint to be skipped during automatic saving.
- **`TRL`** — [Fix type hint in `_generate_and_score_completions`](https://github.com/huggingface/trl/pull/3336) *(Merged Apr 2025)*: fixed a type-annotation bug in the `GRPO` trainer.

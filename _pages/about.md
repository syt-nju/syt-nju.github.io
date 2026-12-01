---
permalink: /
title: "Yuteng Shen"
excerpt: "Post-training algorithm engineer at Tencent FiT, working on high-traffic small models (reranking, tool calling), System One / Jev-like decision models, and agent RL."
author_profile: true
classes: home
---

I am a post-training algorithm engineer at Tencent FiT (Financial Technology), which I joined full-time after completing my B.Eng. in Artificial Intelligence at Nanjing University (2022–2026). Day to day, I mainly build small post-trained models—rerankers, entity retrieval, and tool-calling models—for high-traffic production pipelines. Because serving large traffic under tight latency budgets demands both strong semantic judgment and calibrated probabilities, my work naturally extends to **System One / Jev-like decision models** alongside multi-turn agent RL.

## Focus

- Small models for high-traffic production pipelines (reranking, entity retrieval, and tool calling)
- System One / Jev-like decision models: post-training, calibration, and low-latency serving
- Post-training RL algorithms and multi-turn agent training

## Experience

### Tencent FiT — Post-Training Algorithm Engineer
*July 2025 – Present (Intern → Full-time) · Shenzhen, China*

- **NeoData Financial Data Service**: Train and iterate on most of the small models along NeoData's main pipeline (entity retrieval, reranking, and MCP tool calling) under tight latency budgets. The service handles **30M–50M daily requests** (peaking at 49.8M) as the sole financial data provider for Yuanbao and a core data interface for WorkBuddy.
- **Fin-Multiturn Financial Search Agent**: Core contributor. Extended `verl` in H2 2025 for multi-turn tool-use RL before mature agent frameworks were available; trained a Qwen3-30B-A3B search agent with multi-turn SFT and process-aware RL that surpassed DeepSeek V3.2 on FinSearchComp under the same tool setting.

### Huawei — Algorithm Engineer Intern
*December 2024 – May 2025 · Nanjing, China*

- **DeepSeek-R1 Reproduction**: Introduced DAPO and a high-reward-variance dynamic prompt sampler into the internal RL training framework to mitigate mid-training collapse, extending stable training steps by roughly one third.

## Selected Projects & Open Source

- **[jev](https://github.com/syt-nju/jev)**: Evaluation suite, Chinese transfer experiments, autoresearch fine-tuning protocol, and P800 `vLLM-Kunlun` serving plugin for System One / Kev decision models.
- **[my_cursor](https://github.com/syt-nju/my_cursor)**: Shared Cursor / Claude Code agent workflows, including `blog-to-html` (powering [Visual Reading](/visual-reading/)) and the `experiment-comparison` skill.
- **[Slay2Agent](https://github.com/syt-nju/Slay2Agent)**: Train-free LLM agent with three-layer offline-updated memory for *Slay the Spire 2*.
- **Upstream PRs (2025)**: Merged fixes in [`verl#3034`](https://github.com/verl-project/verl/pull/3034) *(Aug 2025)* and [`TRL#3336`](https://github.com/huggingface/trl/pull/3336) *(Apr 2025)*. More details on [Projects](/projects/).

## Writing & Notes

- **[Writing](/writing/)**: Curated Chinese technical posts (860+ followers, 550k+ reads) covering System One / Kev, RL algorithms, and training frameworks.
- **[Visual Reading](/visual-reading/)**: Standalone interactive HTML breakdowns of papers and engineering blogs.
- **[Reading List](/reading-list/)**: Original papers and blogs worth revisiting.

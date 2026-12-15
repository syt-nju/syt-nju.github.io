---
permalink: /
title: "Yuteng Shen"
excerpt: "Post-training algorithm engineer at Tencent FiT, working on high-traffic small models, System One / Jev-like decision models, agent RL, and auto-research."
author_profile: true
classes: home
---

I am a post-training algorithm engineer at Tencent FiT, working on high-traffic small models (reranking, entity retrieval, tool calling), System One / Jev-like decision models, and multi-turn agent RL.

During my B.Eng. in Artificial Intelligence at Nanjing University, I spent 2022–2024 building a foundation in machine learning, got into post-training during my internship at Huawei, and have stayed focused on it ever since. I prefer thinking from concrete, real problems rather than starting from abstractions.

## What I'm Thinking About

As models get stronger, I am increasingly focused on **auto-research**—automating the propose / verify / memory / curation loop to explore solution spaces for real tasks far more efficiently (see my write-up on [auto-research decomposition & lightweight workflows](https://zhuanlan.zhihu.com/p/2113758593115747513)).

My current bet is that **the highest-leverage human effort belongs in iteratively building the verification loop**: catching reward or metric hacking early, using hard gates plus a few core objectives to push toward the Pareto frontier, and steadily pulling proxy metrics closer to an abstract real-world goal (genuine SOTA on the task). Alongside that, I keep thinking about how humans and AI should divide labor—favoring lightweight `git + skills` workflows over rigid harnesses—to do better research together.

## Selected Writing

- **[做业务和做学术的差别](https://zhuanlan.zhihu.com/p/2015533502347625010)** *(Mar 2026)* — Controlled ablations vs. end-to-end product metrics.
- **[工作价值观 v.s. 学生价值观](https://zhuanlan.zhihu.com/p/1982479217628299773)** *(Dec 2025)* — Shifting priorities after moving from campus into industry.
- **[Auto research 形式化拆解和轻量实现方案](https://zhuanlan.zhihu.com/p/2113758593115747513)** *(Dec 2026)* — Breaking auto-research into propose / verify / memory / curation, with hard-gate verification and lightweight `git + skills` workflows.
- **[开源 Jev-like 方案 Kev：架构、训练校准与实验设计](https://zhuanlan.zhihu.com/p/2110569161231431269)** *(Nov 2026)* — Probing Jev, Kev's bilinear pointer design, calibration ablations, and cross-question transfer.

<p class="section-more">860+ followers and 550k+ reads on Zhihu. <a href="{{ '/writing/' | relative_url }}">All writing &rarr;</a></p>

## Visual Reading

- **[Kev 和 AutoJev 怎么把一个 decoder 改成 Jev]({{ '/files/visual-reading/kev-autojev-decoder-to-jev/' | relative_url }})** — Converting a decoder LLM into a System One decision model.
- **[Qwen3.5 / 3.8 的 3:1 Gated DeltaNet 混合架构到底怎么算]({{ '/files/visual-reading/qwen35-gated-deltanet/' | relative_url }})** — Step-by-step math of hybrid linear and full attention.
- **[RLVR 的「100% 错标也能学」为什么站不住脚]({{ '/files/visual-reading/noisy-data-destructive-rlvr/' | relative_url }})** — Why noisy labels break RLVR beyond surface formatting gains.
- **[Anthropic 怎么设计长程编码 Harness]({{ '/files/visual-reading/anthropic-harness-design/' | relative_url }})** — How verifier loops and harness structure keep long-horizon agents on track.

<p class="section-more">Standalone interactive HTML breakdowns of papers and engineering blogs. <a href="{{ '/visual-reading/' | relative_url }}">All {{ site.data.visual_reading.entries | size }} visualizations &rarr;</a></p>

## Experience

### Tencent FiT — Post-Training Algorithm Engineer
*July 2025 – Present (Intern → Full-time) · Shenzhen, China*

- **NeoData Financial Data Service**: Train and iterate on most of the small models along NeoData's main pipeline (entity retrieval, reranking, and MCP tool calling) under tight latency budgets. The service handles **30M–50M daily requests** (peaking at 49.8M) as the sole financial data provider for Yuanbao and a core data interface for WorkBuddy.
- **Fin-Multiturn Financial Search Agent**: Core contributor. Extended `verl` in H2 2025 for multi-turn tool-use RL before mature agent frameworks were available; trained a Qwen3-30B-A3B search agent with multi-turn SFT and process-aware RL that surpassed DeepSeek V3.2 on FinSearchComp under the same tool setting.

### Huawei — Algorithm Engineer Intern
*December 2024 – May 2025 · Nanjing, China*

- **DeepSeek-R1 Reproduction**: Introduced DAPO and a high-reward-variance dynamic prompt sampler into the internal RL training framework to mitigate mid-training collapse, extending stable training steps by roughly one third.

## Selected Projects

- **[jev](https://github.com/syt-nju/jev)** — Evaluation suite, Chinese transfer experiments, auto-research fine-tuning protocol, and P800 `vLLM-Kunlun` serving plugin for System One / Kev decision models.
- **[my_cursor](https://github.com/syt-nju/my_cursor)** — Shared Cursor / Claude Code agent workflows, including `blog-to-html` (powering [Visual Reading]({{ '/visual-reading/' | relative_url }})) and the `experiment-comparison` skill.

<p class="section-more"><a href="{{ '/projects/' | relative_url }}">More projects &amp; upstream PRs &rarr;</a></p>

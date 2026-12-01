---
title: "Writing"
permalink: /writing/
author_profile: true
---

I treat writing as a way to organize my thoughts and force myself to understand what I have learned more clearly. For me, a good technical blog is less a polished conclusion than a structured trace of learning, where scattered intuition becomes something explicit enough to revisit and reuse. Because of that, much of what I write comes from newly learned material and temporary ideas that are still taking shape.

## What I Write About

- Reading notes and summaries on papers, blogs, and newly learned technical material
- Temporary work ideas and abstract reflections that emerge during day-to-day problem solving
- Retrospective notes on experiences, including what worked, what did not, and what changed my understanding

## Current Direction

I regularly share technical reflections outside formal project documentation, including public writing in Chinese on Zhihu. Across those posts, I have accumulated over 860 followers and more than 550,000 total reads. Most of them are notes written close to the learning process itself, which is why they often focus on fresh concepts, partial understandings, and ideas worth testing rather than only finished conclusions.

Interactive single-file HTML breakdowns live separately under [Visual Reading](/visual-reading/); below is a curated index of standalone written posts.

## Selected Posts

### System One / Jev-like Decision Models

- **[开源 Jev-like 方案 Kev：架构、训练校准与实验设计](https://zhuanlan.zhihu.com/p/2110569161231431269)** *(Nov 2026)*  
  Black-box probing of Jev, Kev's bilinear pointer architecture, its autoresearch evaluation protocol, plus step-aligned calibration ablations and cross-question transfer experiments (with open-source repo & protocol skill).

### Post-Training & RL Algorithms

- **[GRPO v.s. DAPO v.s. GSPO 的个人理解](https://zhuanlan.zhihu.com/p/1933217003654586554)** *(Jul 2025)*  
  From MoE routing-replay sensitivity to token-level vs. sequence-level clipping: tracing how the RL objective evolves from GRPO and DAPO to GSPO.
- **[skill -> RL 训练](https://zhuanlan.zhihu.com/p/2037941987878425494)** *(May 2026)*  
  Folding reusable skills into post-training and thinking through skill-library bloat in self-evolving agents.
- **[为什么在线 RFT 达不到 RLVR 的效果？负样本是关键](https://zhuanlan.zhihu.com/p/1941603697311342965)** *(Aug 2025)*  
  Built on a modified verl sampling pipeline: why pure online RFT memorizes positive trajectories while RLVR's exploration and generalization rely on negative samples.
- **[pass@k reward？可能 work 的点是 query-level 的 focal loss](https://zhuanlan.zhihu.com/p/1946676826341643449)** *(Sep 2025)*  
  Dissecting why optimizing pass@k reward helps in practice—and arguing the real mechanism behaves like query-level focal reweighting.

### RL Training Frameworks & Engineering

- **[RL 训练加速（算法层面）](https://zhuanlan.zhihu.com/p/1923913944650720696)** *(Jul 2025)*  
  Algorithmic levers for attacking the rollout bottleneck in LLM reinforcement learning.
- **[AREAL & verl 框架对比与 Agent 训练中的 rollout 优化问题](https://zhuanlan.zhihu.com/p/1962627256875750808)** *(Oct 2025)*  
  Comparing AREAL and verl on GPU utilization and asynchronous rollout design for agent training.
- **[Verl 0.8.0 版本大更新](https://zhuanlan.zhihu.com/p/2060475105629697225)** *(Jul 2026)*  
  Breaking down verl 0.8.0's architectural refactor for multi-turn agent training and sync/async rollout pipelines.
- **[DAPO 训练一半自己停了？PPO/GRPO/DAPO 中的各种 batchsize 含义总结](https://zhuanlan.zhihu.com/p/1935100573197262987)** *(Aug 2025)*  
  Triggered by a mid-run stop bug: clarifying the easy-to-confuse batch size and step definitions across PPO, GRPO, and DAPO.

### Miscellaneous & Reflections

- **[实习杂谈](https://zhuanlan.zhihu.com/p/1905077157903987176)** *(May 2025)* — Notes from my first LLM algorithm internship and preparing for summer offers.
- **[就业经验与个人观点分享](https://zhuanlan.zhihu.com/p/2025220889348699826)** *(Apr 2026)* — Job-hunting notes and personal takeaways from undergrad to full-time post-training work.
- **[工作价值观 v.s. 学生价值观](https://zhuanlan.zhihu.com/p/1982479217628299773)** *(Dec 2025)* — Reflections on shifting priorities after moving from school into industry.
- **[做业务和做学术的差别](https://zhuanlan.zhihu.com/p/2015533502347625010)** *(Mar 2026)* — Controlled ablations vs. end-to-end product metrics.
- **[华为盘古大模型被指出抄袭阿里 Qwen 大模型是怎么回事？](https://www.zhihu.com/answer/1925314823375263218)** *(Jul 2025)* — A practitioner's perspective from having interned there.

## Why Writing Matters To Me

Writing forces me to turn vague intuition into explicit reasoning. In practice, that habit improves how I debug model behavior, design experiments, and communicate system changes with teammates. Over time, I want this page to become a curated set of the notes that best reflect how I learn, think, and build.

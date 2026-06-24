---
name: paper-draft
description: Academic paper drafting and structure cleanup. Use this skill to draft sections, organize experiment tables, unify terminology, and improve completeness. Do not invent experiments, do not modify training logic, and do not fabricate results.
---

# Paper Draft Skill

## Goal
Turn existing experiment results into a clean paper draft with consistent terminology and logical flow.

## Use this skill for
- Drafting Introduction, Method, Experiments, Conclusion
- Organizing main result tables and ablation tables
- Cleaning placeholders such as [待补充]
- Unifying terms such as stronger high anchor, low-preserving branch, and cross-checkpoint fusion

## Do not use this skill for
- Training new models
- Editing training code or checkpoints
- Inventing missing experiments
- Fabricating baselines or reproduced results

## Working rules
1. Summarize existing results first, then write text.
2. Prioritize paper completeness over new experiments.
3. Keep only the final Ours in the main result table.
4. Put old best, pair search, dynamic fusion, temperature calibration, and high replacement control into the ablation table.
5. If information is missing, say it is missing. Do not guess.
6. Prefer concise, formal academic Chinese in final writing.

## Current paper line
- Problem: in hierarchical CFCBM, optimal high/low abilities do not stably coexist in one checkpoint.
- Method: cross-checkpoint fusion.
- Key conclusion: the best result comes from a stronger high anchor plus a low-preserving branch.
- Current best result: Ours = 80.4798.
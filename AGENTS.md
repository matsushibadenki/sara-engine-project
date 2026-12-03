# Project Output Policy

This repository uses fixed output locations. New code must not create files outside these managed directories.

## Allowed locations

- Training data must live only under `data/`.
- `data/raw/` is for collected source data and exported chat JSONL files.
- `data/processed/` is for cleaned corpora and finalized processed datasets.
- `data/interim/` is for temporary data artifacts created during preprocessing.
- Working files, temporary scratch files, and non-final artifacts must live only under `workspace/`.
- Final model artifacts must live only under `models/`.

## Disallowed locations

- Do not write generated files to the repository root.
- Do not create ad hoc output directories outside `data/raw`, `data/processed`, `data/interim`, `workspace`, or `models`.
- Do not save completed model artifacts under `workspace/`.

## Implementation rule

- Prefer using `src/sara_engine/utils/project_paths.py` for all new read/write paths.
- When adding a new output path, validate it against the managed directories before writing.
- SNN-based AI
- Does not require global gradient backpropagation for correctness or normal runtime learning
- May use bounded backward information such as branch-local activity history, bAP-like events, prediction error, outcome, reward, and neuromodulation, provided updates remain local, sparse, auditable, and do not require differentiating the whole network
- Does not rely on matrix calculations
- Does not rely on GPUs
- Emphasizes accuracy and energy efficiency
- Captions written in the code must be written in English.
- Programs should be written in multiple languages and logs should be displayed in English.

## README and GitHub repository metadata

Keep `README.md` (English), `README.ja.md` (Japanese), and `README.zh-CN.md` (Simplified Chinese) in sync. Record important project information in all three languages, including purpose, usage, license, major research findings, and limitations. During regular pushes, review the GitHub repository description and topics against the README and update them as needed.

`README.md`（英語）、`README.ja.md`（日本語）、`README.zh-CN.md`（簡体字中国語）の内容を揃えてください。目的、使い方、ライセンス、主要な研究結果と限界など、重要な情報は3言語で残してください。定期的なプッシュ時に、GitHubリポジトリの説明文とトピックがREADMEと合っているか確認し、必要に応じて更新してください。

请同步维护 `README.md`（英语）、`README.ja.md`（日语）和 `README.zh-CN.md`（简体中文）。项目目的、使用方法、许可证、主要研究结果和局限等重要信息均以三种语言保留。定期推送时，请核对 GitHub 仓库的简介和主题标签是否与 README 一致，并按需更新。

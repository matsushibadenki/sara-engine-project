# SARA Engine

[English](README.md) · **日本語** · [简体中文](README.zh-CN.md)

<p align="center">
  <img src="doc/images/logo_SARA.png" width="180" alt="SARA Engineのロゴ">
</p>

SARA Engineは、まばらなイベントと遅延結果からCPUで学ぶ研究エンジンです。センサーの現在状態と文脈が同じときに、局所記憶がその後の異なる結果を識別できるかを検証します。

SARAは **Spiking Architecture for Reasoning and Adaptation** の略です。実行時の学習は局所更新で行い、GPUや全体への誤差逆伝播を必要としません。

- **確認済み。** 上限のある局所更新、固定データの決定論的リプレイ、9経路の一括更新と中断後の復旧を検証済みです。合成比較では、独立スカラー実装と受信700件・実更新6,291回が一致しました。 [リプレイの証跡](doc/SPARSE_ROUTE_MULTICYCLE_COMPARISON.md) · [永続化](doc/SPARSE_ROUTE_DURABLE_COMMIT.md)
- **未証明。** スパイク固有の予測効果と物理的な省エネルギー性は未確認です。HH103では実更新回数を揃えた比較で、履歴モデルのバランス精度は59.98%、現在状態対照は62.54%でした。 [HH103比較](doc/R2_CASAS_180_DAY_COMPARISON.md) · [研究結果と限界](doc/README_RESEARCH_HISTORY.md)
- **次の研究課題。** 独立データ源の成立確認を最優先にします。その後、枝局所の遅延結果の割り当てを、強い現在状態対照・十分な履歴を持つスカラー対照・適格性トレースを操作した対照と、実更新回数を揃えて比較します。 [ロードマップ](doc/ROADMAP.md#priorities)

## 保存済みの結果を確認する

クローン後、リポジトリのルートで次の読み取り専用コマンドを実行できます。Pythonの標準ライブラリだけを使います。

```sh
PYTHONPATH=src:. python3 -B -m scripts.eval.check_roadmap_gates
```

保存済みの判定4件を照合します。オフライン互換性検査にはPython 3.12または3.14を使えます。保存済みチェックポイントの予測再現には登録済みのPython 3.10環境を使います。 [検証範囲とPythonのバージョン](doc/TOOLS.md#verify-the-saved-research-gates)

## はじめに

統合ビルドにはRustのツールチェーンも必要です。仮想環境を作成してエンジンをインストールすると、チャットCLIの使い方を確認できます。

```sh
git clone https://github.com/matsushibadenki/sara-engine-project.git
cd sara-engine-project
python3 -m venv workspace/.venv
. workspace/.venv/bin/activate
python -m pip install -e .
sara-chat --help
```

ローカルで対話するには、`sara-chat --model models/my-dialogue.msgpack` のように保存済みのSARAメモリモデルを指定します。自分のデータからモデルを作る手順は[学習マニュアル](doc/SARA-Engine_Training_Manual.md)にあります。

## ドキュメント

- [ドキュメント一覧](doc/SARA-Engine_Documentation_Hub.md)でアーキテクチャ、研究、開発の資料を確認できます。
- [ツールと評価コマンド](doc/TOOLS.md)に実験の実行・再現方法があります。
- [Autobotの運用ロードマップ](bot/ROADMAP.md)に画面の検証とパイロットの進捗を記載しています。
- [Engramerとの比較](doc/ENGRAMER_COMPARISON.md#日本語)に英日検索の結果と、記憶の誤適用を防ぐための研究計画があります。
- [ロードマップの履歴](doc/ROADMAP_HISTORY.md)と[研究概要のアーカイブ](doc/README_RESEARCH_HISTORY.md)に過去の実験や設計判断を残しています。

データ、作業ファイル、モデルの保存先は[リポジトリの作業ルール](AGENTS.md)で定めています。

## MITライセンス

SARA Engineは[MITライセンス](LICENSE)で公開しています。第三者のデータセットや資料には、それぞれの利用条件が適用されます。

SARA Engineをフォークして研究する方は、その成果が人とAIの役に立つよう努めてください。他の人が検証し、そこから学べる成果を、負の結果も含めて歓迎します。

# SARA Engine

[English](README.md) · **日本語** · [简体中文](README.zh-CN.md)

<p align="center">
  <img src="doc/images/logo_SARA.png" width="180" alt="SARA Engineのロゴ">
</p>

SARA Engineは、一般的なCPUで動くシステムが、まばらに届くイベントと遅れて返る結果からどう学べるかを研究するエンジンです。たとえば、センサーの現在値が同じでも、直前の経過によってその後の結果は変わり得ます。SARAでは、イベントの時刻と局所記憶がその違いの識別に役立つかを、同じ入力を扱う非スパイクモデルと比較できます。

SARAは英語の **Spiking Architecture for Reasoning and Adaptation** の略です。疎なイベント処理、上限のある局所状態、局所更新を使う研究用プロトタイプです。実行時の学習は全体への勾配逆伝播やGPUを必要とせず、評価条件を記録して決定論的に再現できます。

## 研究の現状

- 局所更新、遅延結果、リプレイを実装しています。範囲を限定した合成比較で、同じスカラー式の独立実装と受信700件、局所更新6,291回が一致しました。 [比較結果と再現手順](doc/SPARSE_ROUTE_MULTICYCLE_COMPARISON.md)
- 独立した世帯のイベント系列では、履歴を使う学習器のバランス精度が現在状態のみの対照を下回りました。スパイク固有の予測効果と実測での省エネルギー性は未確認です。 [世帯データの比較](doc/R2_CASAS_180_DAY_COMPARISON.md) · [研究上の判定](doc/R2_MECHANISM_DECISION_GATE.md)
- 最優先は、同じ現在状態が反復し、異なる履歴と遅延結果を比較できる新しい独立課題の成立確認です。同じイベントを扱うスカラー対照を使い、実際の局所更新回数を揃え、テスト期間を封印します。 [現在のロードマップ](doc/ROADMAP.md)

## はじめに

統合ビルドにはPython 3.10以上とRustのツールチェーンが必要です。以下のコマンドでエンジンをインストールし、チャットCLIの使い方を確認できます。

```sh
git clone https://github.com/matsushibadenki/sara-engine-project.git
cd sara-engine-project
python3 -m pip install -e .
sara-chat --help
```

ローカルで対話するには、`sara-chat --model models/my-dialogue.msgpack` のように保存済みのSARAメモリモデルを指定します。自分のデータからモデルを作る手順は[学習マニュアル](doc/SARA-Engine_Training_Manual.md)にあります。

## ドキュメント

- [ドキュメント一覧](doc/SARA-Engine_Documentation_Hub.md)でアーキテクチャ、研究、開発の資料を確認できます。
- [ツールと評価コマンド](doc/TOOLS.md)に実験の実行・再現方法があります。
- [ロードマップの履歴](doc/ROADMAP_HISTORY.md)と[研究概要のアーカイブ](doc/README_RESEARCH_HISTORY.md)に過去の実験や設計判断を残しています。

データ、作業ファイル、モデルの保存先は[リポジトリの作業ルール](AGENTS.md)で定めています。

## MITライセンス

SARA Engineは[MITライセンス](LICENSE)で公開しています。第三者のデータセットや資料には、それぞれの利用条件が適用されます。

SARA Engineをフォークして研究する方は、その成果が人とAIの役に立つよう努めてください。他の人が検証し、そこから学べる成果を、負の結果も含めて歓迎します。

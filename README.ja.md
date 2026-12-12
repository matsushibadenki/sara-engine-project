# SARA Engine

[English](README.md) · **日本語** · [简体中文](README.zh-CN.md)

<p align="center">
  <img src="doc/images/logo_SARA.png" width="180" alt="SARA Engineのロゴ">
</p>

SARA Engineは、一般的なCPUで動くシステムが、まばらに届くイベントと遅れて返る結果からどう学べるかを研究するエンジンです。たとえば、センサーの現在値が同じでも、直前の経過によってその後の結果は変わり得ます。SARAでは、イベントの時刻と局所記憶がその違いの識別に役立つかを、同じ入力を扱う非スパイクモデルと比較できます。

SARAは英語の **Spiking Architecture for Reasoning and Adaptation** の略です。疎なイベント処理、上限のある局所状態、局所更新を使う研究用プロトタイプです。実行時の学習は全体への勾配逆伝播やGPUを必要とせず、評価条件を記録して決定論的に再現できます。

## プロジェクトの総評

SARAは、遅延結果からの局所学習をCPUで再現可能に検証する研究基盤です。研究の中心は、同じ現在状態・文脈でも未来が異なる新しい独立課題で、枝ごとの局所記憶が予測を改善するかです。

- **実装の到達点。** 合成比較では、同じ式の独立実装と受信700件、実際の局所更新6,291回が一致しました。SQLiteは9経路の更新と受信IDの消費を一括確定し、重複配送と再起動後の復旧を隔離環境で検証済みです。Autobotの4画面は再起動後に新しいメトリクスへ自動で切り替わります。独立公開者との実HTTPSパイロットは保留中です。 [比較とリプレイ](doc/SPARSE_ROUTE_MULTICYCLE_COMPARISON.md) · [永続化](doc/SPARSE_ROUTE_DURABLE_COMMIT.md) · [Autobot](bot/ROADMAP.md) · [パイロット](doc/ROADMAP_NEXT_READINESS.md#independent-https-publisher-pilot)
- **研究結果。** 合成課題では時間状態を加えると精度が70.8%から90.0%に上がり、不応期を加えた条件も90.0%でした。独立した世帯HH103では、各群56,028回の実更新を揃えた比較で、履歴を使う読み出しのバランス精度は59.98%、現在状態の対照は62.54%でした。Cardingtonは日数と件数を満たしましたが、同じ現在状態で履歴と結果が異なる事例の支持が不足しました。スパイク固有の予測効果と実測での省エネルギー性は未確認です。 [合成実験](doc/EVENT_UNIT_CAUSAL_ISOLATION.md#factorial-v2-result--2026-09-16) · [HH103比較](doc/R2_CASAS_180_DAY_COMPARISON.md) · [Cardington監査](doc/R2_CARDINGTON_SUPPORT_AUDIT.md)
- **今後の優先順位。** 独立課題の成立確認を最優先とします。元の締切時点の値と有効性、初回の完全受信、観測欠測と転送中断を区別できる記録、開発期間の支持を確認します。成立後は、強い現在状態対照、十分な履歴を持つ対照、イベント駆動スカラー対照を使い、実更新回数を揃えて枝への遅延結果の割り当てを検証します。テスト期間を封印し、独立課題での有用性と因果効果を確認するまで追加資源計測を保留します。 [ロードマップ](doc/ROADMAP.md) · [研究上の判定](doc/R2_MECHANISM_DECISION_GATE.md)

**独立課題の再点検（2026年12月12日）**　原記録IDでUTC締切時の観測値・有効性と経路別の初回完全受信を照合できる候補を優先します。受信できる全経路で値と有効性が揃うのが締切後なら、収録件数が多くても現在値として使える記録は0件です。Saint EynardのCampusIoT単独では楽観的な上限でも10,718件不足し、別経路で補える固有の観測数は未確認です。今後はこの照合と開発期間に限った取得の可否を先に確認し、詳細調査を絞ります。訓練180有効日・開発70,212件・両クラスと異なる履歴の支持を引き続き求めます。上限計算では、目録の空白に封印期間が含まれる開発区間も拒否するようにしました。[選定条件](doc/ROADMAP.md#independent-task-selection) · [オフライン検証例](doc/TOOLS.md#independent-source-screening) · [受信記録の監査](doc/ROADMAP_NEXT_READINESS.md#saint-eynard-and-london-loed-ground-receiver-screen)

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

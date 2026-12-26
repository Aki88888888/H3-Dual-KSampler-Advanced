# H3 Dual KSampler Advanced

MiniMax H3用のHigh／Low切り替えノードです。ComfyUIを再起動し、ノード検索で `H3 Dual KSampler Advanced` と入力します。追加ライブラリは不要です。

## 接続例

1. Turboモデルを `ModelSamplingMiniMaxH3` に通し、同じ出力を2本に分岐します。従来の設定例は Video Shift 12、Audio Shift 3 です。
2. 一方は `Load LoRA (Model Only)` でMADを適用して `high_model` へ、もう一方は直接 `low_model` へ接続します。LoRA強度は上流で設定します。後半をLoRA無しにするには適用前のモデルを使います。
3. 既存のH3参照・開始画像・ガイドを処理した `positive` と `latent_image` を接続します。解像度とフレーム数は従来の上流設定を引き継ぎます。両CFGが1.0なら `negative` は省略できます。
4. 出力 `latent` を映像の `VAE Decode` と音声の `VAE Decode (Audio)` の両方に接続し、各VAEは従来通り使用します。

## 設定

既定は Euler、beta、6更新、High／LowのCFGは各1.0。再現比較では元のSeedを入力し、生成後のSeed制御を固定します。

| switch_at_step | High | Low |
|---:|---|---|
| 0 | なし | 1〜6 |
| 1 | 1 | 2〜6 |
| 2 | 1〜2 | 3〜6 |
| 3 | 1〜3 | 4〜6 |
| 6 | 1〜6 | なし |

`switch_at_step` はHighを使う更新数です。境界のσはHighの終点かつLowの始点です。両方で同じ更新を実行することはありません。初期ノイズの投入は最初の一度だけです。Highの通常出力をLowに渡し、途中で強制的にσを0にする処理は行いません。

## Manual Sigmas

標準 `Manual Sigmas` の出力を `manual_sigmas` へ接続します。接続中はノード内の `steps` と `scheduler` に優先し、更新数はσの個数から1を引いた値になります。HighとLowを合わせた映像側のσ列を1本だけ指定します。音声側の変換はH3本体が行います。通常の全ノイズから生成する場合は1から始め、降順で最後に0を含めます。

Video Shift 12のBeta6を手入力する例

```text
1, 0.9917265773, 0.9693593979, 0.9233605266, 0.8206143975, 0.5487077236, 0
```

接続を外すと内蔵schedulerに戻ります。HighとLowでShiftが異なる場合や分割位置が範囲外の場合は実行前にエラーを表示します。

## 検証範囲

ComfyUI標準の2段サンプリングと同じく切り替え時にサンプラーを作り直します。履歴を持つ方式や確率的な方式では分割しない1台と結果が変わる場合があります。推奨はEulerです。

CPU試験ではモデルの読み込みとDiT予測を代替し、ComfyUIのH3 AV変換・ネスト処理・Eulerを通して、2台のKSampler（高度）との一致を確認しました。実モデルでの生成品質・音声の聴感は未確認です。

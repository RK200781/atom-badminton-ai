import argparse
from pathlib import Path

from ultralytics import YOLO


def parse_args():
    parser = argparse.ArgumentParser(description="シャトルコック検出モデルの転移学習")
    parser.add_argument(
        "--name", default="shuttlecock_v5",
        help="学習結果の保存先フォルダ名(runs/<name>)。既存の学習結果を"
             "上書きしないよう、baselineとは別名を指定すること"
             "(デフォルト: shuttlecock_v5)。",
    )
    parser.add_argument(
        "--epochs", type=int, default=50,
        help="学習エポック数(デフォルト: 50。datasets/merged/data.yaml 統合時の"
             "baselineと同じ値)。",
    )
    parser.add_argument(
        "--model", default="yolov8n.pt",
        help="学習を始めるモデル(デフォルト: 事前学習済みの yolov8n.pt。"
             "runs/shuttlecock_v4/weights/best.pt を指定すると、今のモデルに新しい画像を足して学習し直す)。",
    )
    parser.add_argument(
        "--workers", type=int, default=4,
        help="画像を読み込むプロセスの数(デフォルト: 4。検証ではこの2倍になる。"
             "8 だとメモリ 8GB の WSL で空きがほぼ無くなる)。",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    # 事前学習済みのYOLOv8n(nano)モデルを読み込む
    model = YOLO(args.model)

    # project は絶対パスで指定する。
    # ultralytics は project が相対パスだと settings.json の runs_dir(既に .../runs) の
    # 配下に "runs/detect/<project>" のような形で入れ子にしてしまうため。
    PROJECT_DIR = Path(__file__).resolve().parent / "runs"

    # 統合データセットで転移学習
    results = model.train(
        data="datasets/merged/data.yaml",
        epochs=args.epochs,
        imgsz=640,
        batch=16,
        workers=args.workers,
        device=0,             # GPU(RTX3050)を使う指定
        project=PROJECT_DIR,  # 学習結果の保存先フォルダ (runs/<name>)
        name=args.name,
    )
    return results


if __name__ == "__main__":
    main()

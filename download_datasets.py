from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import os
import re
import shutil
import sys
import time

import cv2
import requests
from dotenv import load_dotenv
from roboflow import Roboflow

BASE_DIR = Path(__file__).resolve().parent
DATASETS_DIR = BASE_DIR / "datasets"
MERGED_DIR = DATASETS_DIR / "merged"

# 自前撮影・アノテーション済みのデータセット(Roboflowプロジェクト
# "-kz8ad/atom-badminton-ai")。公開データセット2種と同じく .env のAPIキーで
# ダウンロードする。キーにアクセス権がない場合は警告を出し、
# adwproj・pradyumnaの2つだけで統合を続行する。
EXPERIMENT_DIR = DATASETS_DIR / "experiment"

# 発射機の動画27本(2026-10-31 撮影、1本100枚=2700枚)。上と同じ Roboflow プロジェクトに
# 入っているが、バージョンが作られていないので、画像と枠を1枚ずつ API で取得する。
# クラス名は発射条件(l15-u10-s2 など)なので、すべて shuttlecock にまとめる。
LAUNCHER_DIR = DATASETS_DIR / "launcher27"
LAUNCHER_API = "https://api.roboflow.com/-kz8ad/atom-badminton-ai"
LAUNCHER_PREFIX = "WIN_20261031_"
LAUNCHER_SIZE = (1280, 720)      # 本番のカメラと同じ大きさに縮小する(元は 1920x1080)
# 隣り合うフレームはほぼ同じ絵なので、Roboflow の分割(フレーム単位)は使わず、動画単位で分ける。
LAUNCHER_VALID = {"c-u0-s2", "c-u20-s3", "l15-u10-s3", "r15-u20-s1"}
LAUNCHER_TEST = {"c-u10-s1", "l15-u20-s2", "r15-u0-s3"}

# デモデイ会場の動画4本(2026-12-21 夕方・12-22 朝、Windows のカメラアプリで撮影)。同じプロジェクトに入っている。
# 動画ごとに、最後の 1/4 を評価用にする(全部の動画の様子を学習に入れつつ、評価には学習に使っていない時間を使う)
VENUE_DIR = DATASETS_DIR / "venue"
VENUE_PREFIXES = ("WIN_20261221_", "WIN_20261222_")
VENUE_HOLDOUT = 0.25

SPLITS = ["train", "valid", "test"]

# train_yolo.py / predict_yolo.py が参照する datasets/merged/data.yaml の内容
MERGED_DATA_YAML = """train: train/images
val: valid/images
test: test/images
nc: 1
names: ['shuttlecock']
"""


def download_datasets():
    """.envファイルからAPIキーを読み込む"""
    load_dotenv()
    api_key = os.getenv("ROBOFLOW_API_KEY")

    rf = Roboflow(api_key=api_key)

    # データセット1: AdwProj(911枚)
    project1 = rf.workspace("adwproj").project("shuttlecock-yu8ra")
    version1 = project1.version(6)
    version1.download("yolov8", location=str(DATASETS_DIR / "adwproj"))

    # データセット2: pradyumna(226枚)
    project2 = rf.workspace("pradyumna-r1baa").project("shuttlecock-m9ihi")
    version2 = project2.version(1)
    version2.download("yolov8", location=str(DATASETS_DIR / "pradyumna"))

    # データセット3: 自前撮影(334枚)
    try:
        project3 = rf.workspace("-kz8ad").project("atom-badminton-ai")
        version3 = project3.version(1)
        version3.download("yolov8", location=str(EXPERIMENT_DIR))
    except Exception as e:
        print(f"[警告] 自前撮影データセットをダウンロードできませんでした: {e}")

    print("ダウンロード完了")

    source_dirs = [DATASETS_DIR / "adwproj", DATASETS_DIR / "pradyumna"]

    # ダウンロードに失敗しても、以前のダウンロード分が残っていれば統合対象に
    # 加える。無ければ警告のみ表示して2データセットのままにする。
    if EXPERIMENT_DIR.exists():
        print(f"自前撮影データセットを検出しました: {EXPERIMENT_DIR}")
        source_dirs.append(EXPERIMENT_DIR)
    else:
        print(
            f"[警告] {EXPERIMENT_DIR} が見つかりません。"
            "自前撮影データセットは統合されません。"
        )

    return source_dirs


def _get(url, **kwargs):
    """一時的な失敗は間隔をあけて再試行する。APIキーが表示されないよう、例外に URL は含めない。"""
    for attempt in range(5):
        try:
            response = requests.get(url, timeout=40, **kwargs)
            if response.ok:
                return response
        except requests.RequestException:
            pass
        time.sleep(2 ** attempt)
    raise RuntimeError("Roboflow からの取得に失敗しました")


def download_launcher(api_key, prefixes=(LAUNCHER_PREFIX,), out_dir=LAUNCHER_DIR):
    """名前が prefixes で始まる画像と枠を out_dir/raw/ に取得する(取得済みのものは飛ばす)。"""
    images_dir = out_dir / "raw" / "images"
    json_dir = out_dir / "raw" / "json"
    images_dir.mkdir(parents=True, exist_ok=True)
    json_dir.mkdir(parents=True, exist_ok=True)

    targets = {}
    offset = 0
    while True:
        response = requests.post(
            f"{LAUNCHER_API}/search", params={"api_key": api_key}, timeout=40,
            json={"limit": 250, "offset": offset, "fields": ["id", "name"]})
        if not response.ok:
            raise RuntimeError(f"画像の一覧を取得できません(HTTP {response.status_code})")
        page = response.json().get("results", [])
        if not page:
            break
        targets.update((x["id"], x["name"]) for x in page
                       if x["name"].startswith(tuple(prefixes)))
        offset += len(page)

    def fetch(item):
        image_id, name = item
        stem = Path(name).stem
        json_path, image_path = json_dir / f"{stem}.json", images_dir / f"{stem}.jpg"
        if json_path.exists() and image_path.exists():
            return
        info = _get(f"{LAUNCHER_API}/images/{image_id}", params={"api_key": api_key}).json()["image"]
        info.pop("embedding", None)
        part = image_path.with_suffix(".part")
        part.write_bytes(_get(info["urls"]["original"]).content)
        part.rename(image_path)
        json_path.write_text(json.dumps(info), encoding="utf-8")

    with ThreadPoolExecutor(12) as pool:
        list(pool.map(fetch, targets.items()))
    print(f"{out_dir.name} の画像: {len(targets)} 枚")


def _launcher_split(stem):
    condition = re.fullmatch(rf"{LAUNCHER_PREFIX}(.+)_mp4-\d+", stem).group(1)
    if condition in LAUNCHER_VALID:
        return "valid"
    return "test" if condition in LAUNCHER_TEST else "train"


def _venue_splits():
    """会場の動画:動画ごとに、最後の VENUE_HOLDOUT を評価用に(動画ごとに valid と test を交互に)。"""
    videos = {}
    for json_path in (VENUE_DIR / "raw" / "json").glob("*.json"):
        video, frame = re.fullmatch(r"(.+?)(?:_mp4)?-(\d+)", json_path.stem).groups()
        videos.setdefault(video, []).append((int(frame), json_path.stem))
    split = {}
    for k, video in enumerate(sorted(videos)):
        frames = sorted(videos[video])
        cut = len(frames) - int(round(len(frames) * VENUE_HOLDOUT))
        for i, (_, stem) in enumerate(frames):
            split[stem] = "train" if i < cut else ("valid" if k % 2 == 0 else "test")
    return split


def prepare_launcher(out_dir=LAUNCHER_DIR, split_of=None):
    """raw/ から、縮小した画像と YOLO 形式のラベルを train/valid/test に作る。"""
    split_of = split_of or _launcher_split
    for split in SPLITS:
        for kind in ("images", "labels"):
            folder = out_dir / split / kind
            if folder.exists():
                shutil.rmtree(folder)
            folder.mkdir(parents=True)

    def convert(json_path):
        stem = json_path.stem
        out = out_dir / split_of(stem)
        annotation = json.loads(json_path.read_text(encoding="utf-8")).get("annotation") or {}
        lines = []
        for box in annotation.get("boxes", []):
            width, height = annotation["width"], annotation["height"]
            x, y, w, h = (float(box[k]) for k in ("x", "y", "width", "height"))
            # 画像の外にはみ出した分は切る
            x1, x2 = max(0.0, x - w / 2) / width, min(width, x + w / 2) / width
            y1, y2 = max(0.0, y - h / 2) / height, min(height, y + h / 2) / height
            if x2 <= x1 or y2 <= y1:
                continue
            lines.append(f"0 {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {x2 - x1:.6f} {y2 - y1:.6f}\n")
        image = cv2.imread(str(out_dir / "raw" / "images" / f"{stem}.jpg"))
        if image is None:
            raise RuntimeError(f"画像を読めません: {stem}")
        image = cv2.resize(image, LAUNCHER_SIZE, interpolation=cv2.INTER_AREA)
        if not cv2.imwrite(str(out / "images" / f"{stem}.jpg"), image, [cv2.IMWRITE_JPEG_QUALITY, 95]):
            raise RuntimeError(f"画像を保存できません: {stem}")
        # 発射前のフレームは枠が無い。空のラベルを置き、「シャトル無し」の例として使う
        (out / "labels" / f"{stem}.txt").write_text("".join(lines), encoding="utf-8")

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(convert, sorted((out_dir / "raw" / "json").glob("*.json"))))


def merge_datasets(source_dirs):
    """複数のデータセット(train/valid/testそれぞれにimages・labelsを持つ形式)を
    datasets/merged/ に統合する。

    train_yolo.py / predict_yolo.py はこの datasets/merged/ を直接参照するため、
    ここで images・labels をコピーし、data.yaml も併せて生成する。

    再実行しても常に最新のソースデータセットの内容と一致するよう、
    datasets/merged/ は毎回作り直す(既存の内容は削除される)。
    """
    print(f"\nデータセットを {MERGED_DIR} に統合します...")

    if MERGED_DIR.exists():
        shutil.rmtree(MERGED_DIR)

    total_copied = 0
    total_skipped = 0

    for split in SPLITS:
        dst_images_dir = MERGED_DIR / split / "images"
        dst_labels_dir = MERGED_DIR / split / "labels"
        dst_images_dir.mkdir(parents=True, exist_ok=True)
        dst_labels_dir.mkdir(parents=True, exist_ok=True)

        seen_filenames = set()
        split_copied = 0
        split_skipped = 0

        for src_dir in source_dirs:
            src_images_dir = src_dir / split / "images"
            src_labels_dir = src_dir / split / "labels"

            if not src_images_dir.exists():
                print(f"  [警告] {src_images_dir} が見つかりません。スキップします。")
                continue

            for image_path in sorted(src_images_dir.iterdir()):
                if not image_path.is_file():
                    continue

                # 重複ファイル名がないか確認する。
                # (Roboflowのエクスポートはファイル名にハッシュが含まれるため
                #  通常は衝突しないが、念のため検出して警告し、コピーはスキップする)
                if image_path.name in seen_filenames:
                    print(
                        f"  [警告] ファイル名が重複しています。スキップします: "
                        f"{src_dir.name}/{split}/images/{image_path.name}"
                    )
                    split_skipped += 1
                    continue
                seen_filenames.add(image_path.name)

                shutil.copy2(image_path, dst_images_dir / image_path.name)

                # 対応するラベルファイル(同じファイル名、拡張子だけ.txt)をコピーする
                label_path = src_labels_dir / (image_path.stem + ".txt")
                if label_path.exists():
                    shutil.copy2(label_path, dst_labels_dir / label_path.name)
                else:
                    print(
                        f"  [警告] ラベルファイルが見つかりません: "
                        f"{src_dir.name}/{split}/labels/{label_path.name}"
                    )

                split_copied += 1

        print(f"  {split}: {split_copied} 枚統合(重複スキップ {split_skipped} 枚)")
        total_copied += split_copied
        total_skipped += split_skipped

    (MERGED_DIR / "data.yaml").write_text(MERGED_DATA_YAML, encoding="utf-8")

    print(f"統合完了: 合計 {total_copied} 枚(重複スキップ {total_skipped} 枚)")
    print(f"data.yaml を作成しました: {MERGED_DIR / 'data.yaml'}")


def existing_dirs():
    """ダウンロード済みのデータセット(--no-download のとき)。"""
    return [d for d in (DATASETS_DIR / "adwproj", DATASETS_DIR / "pradyumna", EXPERIMENT_DIR)
            if d.exists()]


if __name__ == "__main__":
    # --no-download: 取得済みのデータから datasets/merged/ を作り直すだけ
    if "--no-download" in sys.argv[1:]:
        dirs = existing_dirs()
    else:
        dirs = download_datasets()
        try:
            download_launcher(os.getenv("ROBOFLOW_API_KEY"))
        except Exception as e:
            print(f"[警告] 発射機の動画の画像をダウンロードできませんでした: {type(e).__name__}")
        try:
            download_launcher(os.getenv("ROBOFLOW_API_KEY"), VENUE_PREFIXES, VENUE_DIR)
        except Exception as e:
            print(f"[警告] 会場の動画の画像をダウンロードできませんでした: {type(e).__name__}")
    if any((LAUNCHER_DIR / "raw" / "json").glob("*.json")):
        prepare_launcher()
        dirs.append(LAUNCHER_DIR)
    if any((VENUE_DIR / "raw" / "json").glob("*.json")):
        splits = _venue_splits()
        prepare_launcher(VENUE_DIR, splits.__getitem__)
        dirs.append(VENUE_DIR)
    merge_datasets(dirs)

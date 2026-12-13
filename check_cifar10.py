import pickle
from pathlib import Path


def load_pickle_file(file_path: Path):
    with file_path.open("rb") as f:
        return pickle.load(f, encoding="bytes")


def main(folder_path: str = "cifar-10-batches-py"):
    base_dir = Path(folder_path)
    meta_file = base_dir / "batches.meta"
    train_batch_1 = base_dir / "data_batch_1"
    test_batch = base_dir / "test_batch"

    if not base_dir.exists() or not train_batch_1.exists():
        print(f"[안내] '{base_dir}' 폴더나 'data_batch_1' 파일을 찾을 수 없습니다.")
        print("CIFAR-10 원본 배치 폴더 경로를 확인해 주세요.")
        return

    if meta_file.exists():
        meta = load_pickle_file(meta_file)
        label_names = [name.decode("utf-8") for name in meta.get(b"label_names", [])]
        print(f"클래스 목록 ({len(label_names)}개): {label_names}")

    batch1 = load_pickle_file(train_batch_1)
    data1 = batch1[b"data"]
    labels1 = batch1[b"labels"]
    print(f"data_batch_1 이미지 배열 shape: {data1.shape}, 샘플 수: {len(labels1)}")

    if test_batch.exists():
        t_batch = load_pickle_file(test_batch)
        print(f"test_batch 이미지 배열 shape: {t_batch[b'data'].shape}, 샘플 수: {len(t_batch[b'labels'])}")


if __name__ == "__main__":
    main()
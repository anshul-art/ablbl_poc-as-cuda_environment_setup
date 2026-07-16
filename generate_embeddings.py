import argparse
from pathlib import Path
import torch

import cv2
import numpy as np
from tqdm import tqdm

from embedding.utils.face_cropper import FaceCropper
from vit_kprpe import Vit_Kprpe_Base

MIN_FILENAME_PARTS = 2


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate per-image .npz embedding files from a directory of employee photos",
    )
    parser.add_argument(
        "--img_dir",
        type=str,
        required=True,
        help="Path to the image directory (parent dir name is used as EmployeeSet)",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Directory where .npz files will be saved (created if it does not exist)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Device to use for inference (default: cuda)",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=128,
        help="Batch size for inference (default: 128)",
    )
    args = parser.parse_args()


    if args.device == "cuda" and torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")


    img_dir = Path(args.img_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    employee_set = img_dir.name

    face_cropper = FaceCropper(
        "models/det_10g.onnx",
        providers=["CUDAExecutionProvider"],
        thresh=0.65,
    )
    vit_kprpe_model = Vit_Kprpe_Base(device=device)

    image_paths = sorted(img_dir.glob("*.jpg"))

    if not image_paths:
        print(f"No .jpg files found in {img_dir}")
        return

    npz_path_list = []
    img_rgb_list = []
    name_list = []
    employee_id_list = []
    vectors_list = []

    for file_path in tqdm(image_paths, desc="Generating embeddings"):
        stem = file_path.stem
        parts = stem.rsplit(maxsplit=1)
        npz_path = output_dir / f"{stem}.npz"

        if len(parts) < MIN_FILENAME_PARTS:
            print(
                f"Skipping {file_path.name}: could not parse name and ID from filename",
            )
            continue

        name = " ".join(parts[:-1])
        employee_id = parts[-1]

        img = cv2.imread(str(file_path))
        if img is None:
            print(f"Could not read {file_path}, skipping")
            continue

        face_crops = face_cropper.get_all_face_crops(img, 1)
        if not face_crops:
            print(f"No face detected in {file_path}, skipping")
            continue

        npz_path_list.append(npz_path)
        name_list.append(name)
        employee_id_list.append(employee_id)

        img_rgb = cv2.cvtColor(face_crops[0], cv2.COLOR_BGR2RGB)
        img_rgb_list.append(img_rgb)

        if len(img_rgb_list) == args.batch_size:
            embeddings = vit_kprpe_model.get_model_embeddings(img_rgb_list)
            vectors_list.extend(list(embeddings))
            img_rgb_list = []

    if img_rgb_list:
        embeddings = vit_kprpe_model.get_model_embeddings(img_rgb_list)
        vectors_list.extend(list(embeddings))


    for vector, name, employee_id, npz_path in zip(vectors_list, name_list, employee_id_list, npz_path_list):
        np.savez(
            npz_path, vector=vector, name=np.array(name), id=np.array(employee_id), EmployeeSet=np.array(employee_set),
        )

if __name__ == "__main__":
    main()

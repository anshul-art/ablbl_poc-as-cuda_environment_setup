import argparse
import csv
import logging
from pathlib import Path

import cv2
import numpy as np
import torch
from pymilvus import MilvusClient

from embedding.utils.face_cropper import FaceCropper
from vit_kprpe import Vit_Kprpe_Base

DEFAULT_VIDEO_FPS = 25

logger = logging.getLogger(__name__)


def draw_bbox_and_label(frame, x1, y1, x2, y2, name, emp_id, score, is_match):
    """Draws a bounding box and label on the given frame."""
    color = (0, 255, 0) if is_match else (0, 0, 255)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    label = f"{name} ({score:.2f})" if is_match else "Unknown"
    
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.5
    thickness = 1
    (w, h), baseline = cv2.getTextSize(label, font, font_scale, thickness)
    
    # Ensure label doesn't draw off the top of the screen
    y_text = max(y1, h + baseline)
    cv2.rectangle(frame, (x1, y_text - h - baseline), (x1 + w, y_text), color, cv2.FILLED)
    cv2.putText(frame, label, (x1, y_text - baseline), font, font_scale, (0, 0, 0), thickness)


def _search_frame(embedding: np.ndarray, client: MilvusClient, collection_name: str) -> tuple[float, dict] | None:
    vector = np.squeeze(np.array(embedding)).tolist()
    results = client.search(
        collection_name=collection_name,
        data=[vector],
        anns_field="vector",
        limit=1,
        output_fields=["employee_id", "name", "employee_set"],
    )
    if not results or not results[0]:
        return None
    top = results[0][0]
    return float(top["distance"]), top["entity"]


def process_second(
    second_idx: int,
    cap: cv2.VideoCapture,
    face_cropper: FaceCropper,
    vit_model: Vit_Kprpe_Base,
    client: MilvusClient,
    collection_name: str,
    output_dir: Path,
    cosine_thresh: float,
    video_fps: int,
    csv_writer: csv.DictWriter,
    stats: dict
) -> None:
    second_label = second_idx + 1
    start_frame = second_idx * video_fps
    save_dir = output_dir / str(second_label)

    for offset in range(video_fps):
        frame_idx = start_frame + offset
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        if not ret or frame is None:
            continue

        stats["total_frames"] += 1

        faces_and_bboxes = face_cropper.get_all_faces_with_bboxes(frame)
        num_faces = len(faces_and_bboxes)
        
        if num_faces == 0:
            stats["frames_with_zero_faces"] += 1
            logger.info("Frame %d (sec %d): no face detected", frame_idx, second_label)
            save_dir.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(save_dir / f"frame_{frame_idx}_no_face.jpg"), frame)
            continue
            
        stats["total_faces"] += num_faces
        annotated_frame = frame.copy()

        for face_crop, (x1, y1, x2, y2) in faces_and_bboxes:
            crop_rgb = cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB)
            embedding = vit_model.get_model_embeddings([crop_rgb])

            result = _search_frame(embedding[0], client, collection_name)
            if result is None:
                continue

            score, entity = result
            name = entity["name"]
            emp_id = entity["employee_id"]
            is_match = score > cosine_thresh

            # Write to CSV
            if csv_writer is not None:
                csv_writer.writerow({
                    "frame_idx": frame_idx,
                    "second_label": second_label,
                    "name": name,
                    "emp_id": emp_id,
                    "cosine": f"{score:.6f}",
                    "match": is_match,
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2
                })
            
            # Draw on frame
            draw_bbox_and_label(annotated_frame, x1, y1, x2, y2, name, emp_id, score, is_match)
            
            if is_match:
                logger.info(
                    "Frame %d (sec %d): MATCH  name=%r  id=%r  cosine=%.4f  bbox=(%d,%d,%d,%d)",
                    frame_idx, second_label, name, emp_id, score, x1, y1, x2, y2
                )
            else:
                logger.info(
                    "Frame %d (sec %d): no match  | closest: name=%r  id=%r  cosine=%.4f  bbox=(%d,%d,%d,%d)",
                    frame_idx, second_label, name, emp_id, score, x1, y1, x2, y2
                )

        save_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(save_dir / f"frame_{frame_idx}_annotated.jpg"), annotated_frame)


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-face tracking video annotation with bounding boxes")
    parser.add_argument("--video", type=str, required=True, help="Path to the .mp4 file")
    parser.add_argument("--db_path", type=str, default="employees.db", help="Path to Milvus DB")
    parser.add_argument("--collection_name", type=str, default="employees", help="Milvus collection")
    parser.add_argument("--output_dir", type=str, default="annotated_multiface", help="Directory for saved frames")
    parser.add_argument("--cosine_thresh", type=float, default=0.53, help="Cosine threshold")
    parser.add_argument("--video_fps", type=int, default=DEFAULT_VIDEO_FPS, help="Video FPS")
    parser.add_argument("--debug_seconds", type=int, default=None, metavar="N", help="Process first N seconds only")
    parser.add_argument("--csv_file", type=str, default="results_multiface.csv", help="CSV output path")
    parser.add_argument("--log_file", type=str, default="annotate_multiface.log", help="Log file path")
    parser.add_argument("--device", type=str, default="cuda", help="Device to use (cuda or cpu)")
    
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(args.log_file, encoding="utf-8")],
    )

    video_path = Path(args.video).resolve()
    if not video_path.exists():
        logger.error("Video file not found: %s", video_path)
        return

    output_dir = Path(args.output_dir).resolve()
    
    if args.device == "cuda" and torch.cuda.is_available():
        device = "cuda"
    else:
        device = "cpu"

    face_cropper = FaceCropper("models/det_10g.onnx", providers=["CUDAExecutionProvider"], thresh=0.65)
    vit_model = Vit_Kprpe_Base(device=device)
    client = MilvusClient(uri=args.db_path)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        logger.error("Could not open video: %s", video_path)
        client.close()
        return

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    total_seconds = total_frames // args.video_fps

    seconds_to_process = total_seconds
    if args.debug_seconds is not None:
        seconds_to_process = min(args.debug_seconds, total_seconds)
        logger.info("Video: %s | frames=%d | debug_seconds=%d", video_path.name, total_frames, seconds_to_process)
    else:
        logger.info("Video: %s | frames=%d", video_path.name, total_frames)

    csv_path = Path(args.csv_file)
    csv_fields = ["frame_idx", "second_label", "name", "emp_id", "cosine", "match", "x1", "y1", "x2", "y2"]
    
    stats = {"total_frames": 0, "total_faces": 0, "frames_with_zero_faces": 0}

    with csv_path.open("w", newline="", encoding="utf-8") as csv_fh:
        writer = csv.DictWriter(csv_fh, fieldnames=csv_fields)
        writer.writeheader()

        for s in range(seconds_to_process):
            process_second(
                second_idx=s,
                cap=cap,
                face_cropper=face_cropper,
                vit_model=vit_model,
                client=client,
                collection_name=args.collection_name,
                output_dir=output_dir,
                cosine_thresh=args.cosine_thresh,
                video_fps=args.video_fps,
                csv_writer=writer,
                stats=stats
            )

    logger.info("CSV saved to %s", csv_path.resolve())
    cap.release()
    client.close()
    
    # Print Summary
    print("\n" + "="*40)
    print("           ANNOTATION SUMMARY           ")
    print("="*40)
    print(f"Total frames processed: {stats['total_frames']}")
    print(f"Total faces detected:   {stats['total_faces']}")
    avg_faces = stats['total_faces'] / max(1, stats['total_frames'])
    print(f"Avg faces per frame:    {avg_faces:.2f}")
    print(f"Frames with 0 faces:    {stats['frames_with_zero_faces']}")
    print("="*40 + "\n")

if __name__ == "__main__":
    main()

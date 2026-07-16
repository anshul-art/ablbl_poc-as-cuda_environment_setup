
---

# Employee Attendance & Face Recognition Pipeline

This project provides a complete pipeline for processing CCTV footage, generating face embeddings using AdaFace/ViT, and performing vector searches via Milvus to identify employees and annotate video frames.

## 📋 Prerequisites

* **Python:** 3.12 (required for compatibility with `uv` environment)
* **Package Manager:** [uv](https://github.com/astral-sh/uv)
* **Models & Data:** Access to the project Google Drive folders.

---

## 🚀 Getting Started

### 1. Data Acquisition
Download the Employee photos and CCTV footage from the drive and save them into the root directory of this repository.
* 🔗 [Download Data & Video](https://drive.google.com/drive/u/0/folders/1IeDU78ZJFjzjtkfRXBrw5SP7cqi-BzoN)

### 2. Environment & Model Directory Setup
Initialize the virtual environment and create a folder for the face detector weights.
```bash
uv sync -p 3.12
mkdir models
```

* 🔗 [Download Face Detector Model](https://drive.google.com/file/d/1TATqbxXPJhnB3glvf_kPxkXC1d0niTxT/view?usp=drive_link)
* *Save the downloaded file into the `models/` directory.*

---

## 🛠️ Execution Pipeline

### 3. Initial Run & Dependency Setup
Run the embedding script to download the necessary models and prepare the environment.

```bash
uv run generate_embeddings.py \
  --img_dir EmployeePhotoSet1 \
  --output_dir employee_pics_npz_files
```

> [!IMPORTANT]

> Linux Users: You may see a message stating [INFO] Successfully installed rpe_ops. Restart Application.... This is a known false positive; rpe_index is not yet installed. Please proceed to Step 5 for the actual installation.

> [!CAUTION]

> macOS Users: This command will likely end with a FileNotFoundError regarding pretrained_model/model.pt. This is expected at this stage. Please follow Step 4 to resolve this.

### 4. Build Configuration (macOS Only)

Before building rpe_index on macOS, you must manually disable OpenMP flags, as they are not supported by the default Clang compiler.

Open the following file:
`./cvlface_adaface_vit_base_kprpe_webface12m/models/vit_kprpe/RPE/rpe_ops/setup.py`

Locate the extra_compile_args definition.

Remove the -fopenmp flag to match the configuration below:

**Change this:**

```python
extra_compile_args = dict(cxx=['-fopenmp', '-O3'], nvcc=['-O3'])
```

**To this:**

```python
extra_compile_args = dict(nvcc=['-O3'])
```

### 5. Build `rpe_index`
Now that the files are present, navigate to the RPE directory to build the index manually.
```bash
cd cvlface_adaface_vit_base_kprpe_webface12m/models/vit_kprpe/RPE/rpe_ops
rm -rf rpe_index.egg-info/ build/ __pycache__/
uv pip install . --no-build-isolation
cd -
```

### 6. Generate Final Employee Embeddings
Rerun the generation for both photo sets to ensure all embeddings are correctly processed with the now-installed `rpe_index`.

**Process Set 1:**
```bash
uv run generate_embeddings.py \
  --img_dir EmployeePhotoSet1 \
  --output_dir employee_pics_npz_files
```

**Process Set 2:**
```bash
uv run generate_embeddings.py \
  --img_dir EmployeePhotoSet2 \
  --output_dir employee_pics_npz_files
```

> **Note on Naming Convention:** Image files should follow the format `Name ID.jpg` (e.g., `Akash H L ABL188.jpg`). The system extracts the ID from the end of the filename.

### 7. Ingest Data into Milvus
Insert the generated embeddings and employee metadata into the Milvus collection.
```bash
uv run ingest_to_milvus.py \
  --npz_dir employee_pics_npz_files/ \
  --db_path employees.db \
  --collection_name employees
```

---

## 📹 Video Processing & Annotation

### 8. Annotate Video Frames
Detect faces in the CCTV footage and match them against the database.
```bash
uv run annotate_video.py \
  --video Male\ Exit.mp4 \
  --db_path employees.db \
  --collection_name employees \
  --output_dir employee_output_frames_by_second \
  --photo_sets_root . \
  --cosine_thresh 0.53 \
  --video_fps 25 \
  --save_below_thresh \
  --unknown_overlay
```

> **Note:** Remove --unknown_overlay to display the closest identified match rather than the red "Unknown" watermark.

### 9. Create Final Video
Consolidate the annotated frames and compile them into a single output video.

```bash
# 1. Consolidate frames
mkdir employee_frames_single_dir
find employee_output_frames_by_second -name "*.jpg" -exec cp {} employee_frames_single_dir \;

# 2. Generate video
uv run create_video_from_frames.py \
  --frames_dir employee_frames_single_dir \
  --output male_exit_output.mp4 \
  --fps 25
```

### 10. Example Output Frame

![Example output frame](frame_648_match.jpg)


### 11. On entry video using x_start and x_end params

```bash
uv run annotate_video_roi.py
  --video Male\ Entry.mp4 \
  --x_start 680 \
  --x_end 1020 \
  --db_path employees.db \
  --collection_name employees \
  --output_dir annotated_male_entry_3min \
  --log_file entry_slice.log \
  --csv_file entry_results.csv \
  --save_below_thresh
```

---

from __future__ import division
import os
import os.path as osp
import cv2
import numpy as np
import onnxruntime
from skimage import transform as trans

onnxruntime.set_default_logger_severity(3)
##############################################################################
# Face alignment utilities
##############################################################################
arcface_src = np.array(
    [[38.2946, 51.6963],
     [73.5318, 51.5014],
     [56.0252, 71.7366],
     [41.5493, 92.3655],
     [70.7299, 92.2041]],
    dtype=np.float32
)
arcface_src = np.expand_dims(arcface_src, axis=0)

def estimate_norm(lmk, image_size=112):
    """Estimate the transformation matrix (M) given 5 facial landmarks."""
    tform = trans.SimilarityTransform()
    lmk_tran = np.insert(lmk, 2, values=np.ones(5), axis=1)
    min_error = float('inf')
    min_M = None

    if image_size == 112:
        src = arcface_src
    else:
        scale_factor = float(image_size) / 112.0
        src = arcface_src * scale_factor

    # There's only 1 set of 5 points in arcface_src, so we do a trivial loop
    for i in range(src.shape[0]):
        tform.estimate(lmk, src[i])
        M = tform.params[0:2, :]
        results = np.dot(M, lmk_tran.T).T
        error = np.sum(np.sqrt(np.sum((results - src[i]) ** 2, axis=1)))
        if error < min_error:
            min_error = error
            min_M = M
    return min_M

def norm_crop(img, landmark, image_size=112):
    """Perform normalized face crop using estimated transformation (ArcFace style)."""
    M = estimate_norm(landmark, image_size)
    warped = cv2.warpAffine(img, M, (image_size, image_size), borderValue=0.0)
    return warped


##############################################################################
# SCRFD face detector that supports multi-scale autodetect
##############################################################################
class SCRFD:
    def __init__(self, model_file, providers=['CUDAExecutionProvider']):
        """
        Initialize SCRFD with a .onnx model and specified providers.
        This version includes a 'autodetect' function to replicate
        old 2-pass logic (640x640 and 128x128).
        """
        assert osp.exists(model_file), f"SCRFD model file not found: {model_file}"
        self.model_file = model_file
        self.session = onnxruntime.InferenceSession(self.model_file, providers=providers)

        self.batched = False
        self.center_cache = {}
        self.nms_thresh = 0.4
        self.det_thresh = 0.5

        self._init_vars()

    def _init_vars(self):
        input_cfg = self.session.get_inputs()[0]
        input_shape = input_cfg.shape
        if isinstance(input_shape[2], str):
            # dynamic shape
            self.input_size = None
        else:
            # (channels, height, width) -> (width, height)
            self.input_size = tuple(input_shape[2:4][::-1])

        self.input_name = input_cfg.name
        outputs = self.session.get_outputs()
        if len(outputs[0].shape) == 3:
            self.batched = True
        self.output_names = [o.name for o in outputs]

        self.input_mean = 127.5
        self.input_std = 128.0

        # Figure out which SCRFD variant by # of outputs
        self.use_kps = False
        self._num_anchors = 1
        out_count = len(outputs)
        if out_count == 6:
            # FMC=3, no keypoints
            self.fmc = 3
            self._feat_stride_fpn = [8, 16, 32]
            self._num_anchors = 2
        elif out_count == 9:
            # FMC=3 with keypoints
            self.fmc = 3
            self._feat_stride_fpn = [8, 16, 32]
            self._num_anchors = 2
            self.use_kps = True
        elif out_count == 10:
            # FMC=5, no keypoints
            self.fmc = 5
            self._feat_stride_fpn = [8, 16, 32, 64, 128]
        elif out_count == 15:
            # FMC=5, with keypoints
            self.fmc = 5
            self._feat_stride_fpn = [8, 16, 32, 64, 128]
            self.use_kps = True

    def prepare(self, ctx_id=0, **kwargs):
        """You can set thresholds / input_size here if needed."""
        if ctx_id < 0:
            self.session.set_providers(['CPUExecutionProvider'])
        nms_thresh = kwargs.get('nms_thresh', None)
        if nms_thresh is not None:
            self.nms_thresh = nms_thresh
        det_thresh = kwargs.get('det_thresh', None)
        if det_thresh is not None:
            self.det_thresh = det_thresh
        input_size = kwargs.get('input_size', None)
        if input_size is not None and self.input_size is None:
            self.input_size = input_size

    def forward(self, img, threshold):
        """
        Forward pass: 'img' should be the preprocessed (resized/padded)
        image to match the model input size.
        """
        import cv2
        import numpy as np

        scores_list = []
        bboxes_list = []
        kpss_list = []

        h_img, w_img = img.shape[:2]
        # Create a blob for dnn
        blob = cv2.dnn.blobFromImage(
            img,
            scalefactor=1.0/self.input_std,
            size=(w_img, h_img),
            mean=(self.input_mean, self.input_mean, self.input_mean),
            swapRB=True
        )
        # Run forward
        net_outs = self.session.run(self.output_names, {self.input_name: blob})

        input_height = blob.shape[2]
        input_width = blob.shape[3]

        # For each feature stride
        for idx, stride in enumerate(self._feat_stride_fpn):
            if self.batched:
                # If model supports batch dimension
                scores = net_outs[idx][0]
                bbox_preds = net_outs[idx + self.fmc][0] * stride
                if self.use_kps:
                    kps_preds = net_outs[idx + self.fmc * 2][0] * stride
            else:
                # No batch dimension
                scores = net_outs[idx]
                bbox_preds = net_outs[idx + self.fmc] * stride
                if self.use_kps:
                    kps_preds = net_outs[idx + self.fmc * 2] * stride

            height = input_height // stride
            width = input_width // stride
            key = (height, width, stride)

            if key in self.center_cache:
                anchor_centers = self.center_cache[key]
            else:
                # Generate anchor centers
                anchor_centers = np.stack(
                    np.mgrid[:height, :width][::-1], axis=-1
                ).astype(np.float32)
                anchor_centers = (anchor_centers * stride).reshape((-1, 2))

                if self._num_anchors > 1:
                    anchor_centers = np.stack([anchor_centers]*self._num_anchors, axis=1)
                    anchor_centers = anchor_centers.reshape((-1, 2))

                if len(self.center_cache) < 100:
                    self.center_cache[key] = anchor_centers

            # Keep only indices where score >= threshold
            pos_inds = np.where(scores >= threshold)[0]
            # Decode bounding boxes
            bboxes = self.distance2bbox(anchor_centers, bbox_preds)

            pos_scores = scores[pos_inds]
            pos_bboxes = bboxes[pos_inds]

            scores_list.append(pos_scores)
            bboxes_list.append(pos_bboxes)

            # Keypoints
            if self.use_kps:
                kpss = self.distance2kps(anchor_centers, kps_preds).reshape((-1, 5, 2))
                pos_kpss = kpss[pos_inds]
                kpss_list.append(pos_kpss)

        return scores_list, bboxes_list, kpss_list

    @staticmethod
    def distance2bbox(points, distance):
        """Decode distance predictions into bounding boxes."""
        x1 = points[:, 0] - distance[:, 0]
        y1 = points[:, 1] - distance[:, 1]
        x2 = points[:, 0] + distance[:, 2]
        y2 = points[:, 1] + distance[:, 3]
        return np.stack([x1, y1, x2, y2], axis=-1)

    @staticmethod
    def distance2kps(points, distance):
        """Decode distance predictions into keypoints."""
        preds = []
        for i in range(0, distance.shape[1], 2):
            px = points[:, i % 2] + distance[:, i]
            py = points[:, i % 2 + 1] + distance[:, i + 1]
            preds.append(px)
            preds.append(py)
        return np.stack(preds, axis=-1)

    def detect(self, img, input_size=None, thresh=None, max_num=0, metric='default'):
        """
        Single-scale detection with resizing/padding.
        If max_num=0, no limit on faces returned.
        """
        import cv2
        import numpy as np

        if thresh is None:
            thresh = self.det_thresh

        if input_size is None:
            if self.input_size is None:
                raise ValueError("Model input size not specified.")
            input_size = self.input_size

        # Resize + pad
        im_ratio = float(img.shape[0]) / img.shape[1]
        model_ratio = float(input_size[1]) / input_size[0]
        if im_ratio > model_ratio:
            new_height = input_size[1]
            new_width = int(new_height / im_ratio)
        else:
            new_width = input_size[0]
            new_height = int(new_width * im_ratio)
        scale = float(new_height) / img.shape[0]

        resized_img = cv2.resize(img, (new_width, new_height))
        det_img = np.zeros((input_size[1], input_size[0], 3), dtype=np.uint8)
        det_img[:new_height, :new_width, :] = resized_img

        scores_list, bboxes_list, kpss_list = self.forward(det_img, thresh)

        # Merge
        scores = np.vstack(scores_list)
        scores_ravel = scores.ravel()
        order = scores_ravel.argsort()[::-1]

        bboxes = np.vstack(bboxes_list) / scale

        if self.use_kps:
            kpss = np.vstack(kpss_list) / scale
        else:
            kpss = None

        pre_det = np.hstack((bboxes, scores)).astype(np.float32, copy=False)
        pre_det = pre_det[order, :]
        keep = self.nms(pre_det)
        det = pre_det[keep, :]
        if self.use_kps:
            kpss = kpss[order, :, :]
            kpss = kpss[keep, :, :]

        # If we only want top max_num
        if max_num > 0 and det.shape[0] > max_num:
            area = (det[:, 2] - det[:, 0]) * (det[:, 3] - det[:, 1])
            img_center = (img.shape[0] // 2, img.shape[1] // 2)
            offsets = np.vstack([
                (det[:, 0] + det[:, 2]) / 2 - img_center[1],
                (det[:, 1] + det[:, 3]) / 2 - img_center[0]
            ])
            offset_dist_squared = np.sum(np.power(offsets, 2.0), 0)

            if metric == 'max':
                values = area
            else:
                values = area - offset_dist_squared * 2.0

            bindex = np.argsort(values)[::-1]
            bindex = bindex[0:max_num]
            det = det[bindex, :]
            if self.use_kps:
                kpss = kpss[bindex, :]

        return det, kpss

    def autodetect(self, img, max_num=1, metric='default', thresh=0.5):
        """
        Multi-scale detection (640x640 + 128x128),
        combine, final NMS, pick top faces up to max_num.
        """
        # Pass 1
        det1, kpss1 = self.detect(img, input_size=(640, 640), thresh=thresh, max_num=0)
        # Pass 2
        det2, kpss2 = self.detect(img, input_size=(128, 128), thresh=thresh, max_num=0)

        if (det1.shape[0] == 0) and (det2.shape[0] == 0):
            return np.array([]), None
        elif det1.shape[0] > 0 and det2.shape[0] == 0:
            bboxes_all = det1
            kpss_all = kpss1
        elif det1.shape[0] == 0 and det2.shape[0] > 0:
            bboxes_all = det2
            kpss_all = kpss2
        else:
            bboxes_all = np.concatenate([det1, det2], axis=0)
            if self.use_kps and (kpss1 is not None) and (kpss2 is not None):
                kpss_all = np.concatenate([kpss1, kpss2], axis=0)
            else:
                kpss_all = None

        keep = self.nms(bboxes_all)
        bboxes_all = bboxes_all[keep, :]
        if self.use_kps and kpss_all is not None:
            kpss_all = kpss_all[keep, :, :]

        # If we only want top max_num
        if max_num > 0 and bboxes_all.shape[0] > max_num:
            area = (bboxes_all[:, 2] - bboxes_all[:, 0]) * (bboxes_all[:, 3] - bboxes_all[:, 1])
            img_center = (img.shape[0] // 2, img.shape[1] // 2)
            offsets = np.vstack([
                (bboxes_all[:, 0] + bboxes_all[:, 2]) / 2 - img_center[1],
                (bboxes_all[:, 1] + bboxes_all[:, 3]) / 2 - img_center[0]
            ])
            offset_dist_squared = np.sum(np.power(offsets, 2.0), 0)

            if metric == 'max':
                values = area
            else:
                values = area - offset_dist_squared * 2.0

            bindex = np.argsort(values)[::-1]
            bindex = bindex[0:max_num]
            bboxes_all = bboxes_all[bindex, :]
            if self.use_kps and kpss_all is not None:
                kpss_all = kpss_all[bindex, :]

        return bboxes_all, kpss_all

    def nms(self, dets):
        """Standard NMS for bounding boxes."""
        if dets.shape[0] == 0:
            return []
        thresh = self.nms_thresh
        x1 = dets[:, 0]
        y1 = dets[:, 1]
        x2 = dets[:, 2]
        y2 = dets[:, 3]
        scores = dets[:, 4]

        areas = (x2 - x1 + 1) * (y2 - y1 + 1)
        order = scores.argsort()[::-1]

        keep = []
        while order.size > 0:
            i = order[0]
            keep.append(i)
            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])
            w = np.maximum(0.0, xx2 - xx1 + 1)
            h = np.maximum(0.0, yy2 - yy1 + 1)
            inter = w * h
            ovr = inter / (areas[i] + areas[order[1:]] - inter)
            inds = np.where(ovr <= thresh)[0]
            order = order[inds + 1]
        return keep


##############################################################################
# FaceCropper: Now returns a list of *all* face crops
##############################################################################
class FaceCropper:
    """
    This replicates old code's multi-scale approach by default using autodetect().
    But we now return *all* faces, not just one.
    """
    def __init__(self, det_model_path, thresh, providers=['CUDAExecutionProvider']):
        """
        Initialize the FaceCropper with the specified SCRFD model & threshold.
        """
        self.detector = SCRFD(model_file=det_model_path, providers=providers)
        self.detector.det_thresh = thresh
        self.detector.prepare(0)  # optional

    def get_all_face_crops(self, img, get_faces=1):
        """
        Reads the input image, performs multi-scale detection (no upper limit, max_num=0),
        and returns a list of face crops (aligned if keypoints exist).
        
        If get_faces == 1, returns the face whose nose is closest to the center.
        """
        # Detect all faces
        bboxes, kpss = self.detector.autodetect(img, max_num=0, metric='max',
                                                thresh=self.detector.det_thresh)

        if bboxes.shape[0] == 0:
            return []

        # Get image center
        image_center = (img.shape[1] / 2, img.shape[0] / 2)

        # Store crops
        face_crops = []
        nose_distances = []

        for i in range(bboxes.shape[0]):
            x1, y1, x2, y2, score = bboxes[i].astype(int)

            if (kpss is not None) and (kpss.shape[0] > 0):
                face_kps = kpss[i]

                # Calculate distance of nose (3rd keypoint) from image center
                nose_x, nose_y = face_kps[2]
                nose_dist = ((nose_x - image_center[0])**2 + (nose_y - image_center[1])**2)**0.5
                nose_distances.append(nose_dist)

                # Get aligned face crop
                aligned_face = norm_crop(img, face_kps, image_size=112)
                face_crops.append(aligned_face)
            else:
                # Bounding box crop fallback
                crop = img[y1:y2, x1:x2]
                face_crops.append(crop)
                nose_distances.append(float("inf"))  # Assign a high distance for bbox crops

        # If get_faces == 1, return the face with the nose closest to the center
        if get_faces == 1:
            closest_face_idx = int(np.argmin(nose_distances))
            return [face_crops[closest_face_idx]]

        if get_faces > 1:
            return face_crops[:get_faces]

        if get_faces == "all":
            return face_crops

        print("get_faces must be greater than 1 or 1 or 'all'.")
        return face_crops

    def get_all_faces_with_bboxes(self, img):
        """
        Reads the input image, performs multi-scale detection,
        and returns a list of tuples: (aligned_face_crop, (x1, y1, x2, y2))
        """
        # Detect all faces
        bboxes, kpss = self.detector.autodetect(img, max_num=0, metric='max',
                                                thresh=self.detector.det_thresh)

        if bboxes.shape[0] == 0:
            return []

        # Store crops and bboxes
        faces_and_bboxes = []

        for i in range(bboxes.shape[0]):
            x1, y1, x2, y2, score = bboxes[i].astype(int)

            if (kpss is not None) and (kpss.shape[0] > 0):
                face_kps = kpss[i]
                # Get aligned face crop
                aligned_face = norm_crop(img, face_kps, image_size=112)
                faces_and_bboxes.append((aligned_face, (x1, y1, x2, y2)))
            else:
                # Bounding box crop fallback
                crop = img[y1:y2, x1:x2]
                faces_and_bboxes.append((crop, (x1, y1, x2, y2)))

        return faces_and_bboxes




##############################################################################
# Helper function to save the returned crops
##############################################################################
def save_crops(faces, out_dir, base_name="face_output"):
    """
    Save a list of face crops to disk. E.g., base_name=some_image.
    The i-th face is named 'some_image_face_{i+1}.jpg'.
    """
    if not os.path.isdir(out_dir):
        os.makedirs(out_dir)

    for i, face in enumerate(faces):
        out_path = os.path.join(out_dir, f"{base_name}_face_{i+1}.jpg")
        cv2.imwrite(out_path, face)
        print(f"Saved face {i+1} at: {out_path}")


##############################################################################
# Example usage
##############################################################################
# if __name__ == "__main__":
#     det_model_path = r"original_models\det_10g.onnx"
#     test_img_path = r"C:\D_Drive\WORKS\AIMONK\AIMONK_PROJECTS\Face_Recognition_Project\TESTINGS\Landmark_Mapping\test_multi_face\folder_1\8E472AB8-9C4A-4375-B0E9-202D03414AFA.jpg"
#     output_folder = r"C:\D_Drive\WORKS\AIMONK\AIMONK_PROJECTS\Face_Recognition_Project\TESTINGS\Landmark_Mapping\output_new"

#     cropper = FaceCropper(det_model_path=det_model_path, thresh=0.5)

#     # Get all faces from the image
#     all_faces = []
#     img = cv2.imread(test_img_path)
#     if img is None:
#         print(f"Error: Could not read {test_img_path}")        
#     else:
#         all_faces = cropper.get_all_face_crops(img, get_faces=1)

#     # Save them if you want:
#     #   e.g., test_img.jpg => base_name="test_img"
#     image_name = osp.splitext(osp.basename(test_img_path))[0]
#     save_crops(all_faces, out_dir=output_folder, base_name=image_name)

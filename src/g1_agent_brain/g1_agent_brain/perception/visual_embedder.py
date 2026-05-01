"""DINOv2-small visual embedder via ONNX Runtime.

No torch dependency — only onnxruntime + numpy + cv2.
Produces 384-dim L2-normalized embeddings for image crops.
"""

import logging

import cv2
import numpy as np
import onnxruntime as ort

logger = logging.getLogger(__name__)

DINOV2_INPUT_SIZE = 224
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32) #from official doc
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class VisualEmbedder:
    """Thin wrapper around a DINOv2-small ONNX model."""

    def __init__(self, model_path: str, use_cuda: bool = False):
        if use_cuda:
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        else:
            providers = ["CPUExecutionProvider"]
        self._session = ort.InferenceSession(model_path, providers=providers)
        actual = self._session.get_providers()
        logger.info("VisualEmbedder loaded %s (providers: %s)", model_path, actual)

    def embed_crop(self, crop_bgr: np.ndarray) -> np.ndarray:
        """Return a 384-dim L2-normalized embedding for a single BGR crop."""
        tensor = self._preprocess(crop_bgr)
        outputs = self._session.run(None, {"pixel_values": tensor})
        # pooler_output is the CLS token embedding, shape (1, 384)
        vec = outputs[1][0].astype(np.float32)
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec /= norm
        return vec

    def embed_crops(self, crops_bgr: list[np.ndarray]) -> list[np.ndarray]:
        """Batch-embed multiple crops."""
        if not crops_bgr:
            return []
        batch = np.concatenate([self._preprocess(c) for c in crops_bgr], axis=0)
        outputs = self._session.run(None, {"pixel_values": batch})
        vecs = outputs[1].astype(np.float32)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        norms = np.maximum(norms, 1e-8)
        vecs /= norms
        return [vecs[i] for i in range(vecs.shape[0])]

    @staticmethod
    def _preprocess(bgr: np.ndarray) -> np.ndarray:
        """Resize, normalize, convert to NCHW float32 tensor."""
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (DINOV2_INPUT_SIZE, DINOV2_INPUT_SIZE))
        arr = resized.astype(np.float32) / 255.0
        arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
        # HWC → CHW → NCHW
        return arr.transpose(2, 0, 1)[np.newaxis]

    @staticmethod
    def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
        """Cosine similarity between two L2-normalized vectors."""
        return float(np.dot(a, b))

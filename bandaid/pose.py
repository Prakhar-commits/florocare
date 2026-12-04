"""MediaPipe Pose (Tasks API) -> elbow->wrist segments. Lazy-loaded; optional."""
import cv2
import numpy as np

ELBOW_WRIST = ((13, 15), (14, 16))  # (left), (right)


class ArmPose:
    def __init__(self, model_path: str, min_vis: float = 0.5):
        self.min_vis = min_vis
        self.lm = None
        try:
            import mediapipe as mp
            from mediapipe.tasks.python import BaseOptions, vision
            opts = vision.PoseLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=model_path),
                running_mode=vision.RunningMode.IMAGE)
            self.lm = vision.PoseLandmarker.create_from_options(opts)
            self.mp = mp
        except Exception:  # model missing / API change -> skin-PCA fallback
            self.lm = None

    def segments(self, img_bgr: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
        """Visible (elbow, wrist) pixel pairs for each arm."""
        if self.lm is None:
            return []
        h, w = img_bgr.shape[:2]
        rgb = np.ascontiguousarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
        res = self.lm.detect(self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb))
        out = []
        for person in res.pose_landmarks:
            for e, wr in ELBOW_WRIST:
                a, b = person[e], person[wr]
                if min(a.visibility, b.visibility) >= self.min_vis:
                    out.append((np.array([a.x * w, a.y * h]), np.array([b.x * w, b.y * h])))
        return out

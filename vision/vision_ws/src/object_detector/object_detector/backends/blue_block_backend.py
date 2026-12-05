import cv2
import numpy as np

from .base import Detection, DetectorBackend


class BlueBlockBackend(DetectorBackend):

    def predict(self, bgr_image):

        b, g, r = cv2.split(
            bgr_image.astype(np.float32)
        )

        mask = (
            (b > 140) &
            (g > 90) &
            (r < 0.78*g) &
            (b > 0.85*g)
        ).astype(np.uint8) * 255

        mask = cv2.morphologyEx(
            mask,
            cv2.MORPH_OPEN,
            np.ones((3, 3), np.uint8)
        )

        n, labels, stats, centers = (
            cv2.connectedComponentsWithStats(mask)
        )

        if n <= 1:
            return [], None

        best = 1 + np.argmax(
            stats[1:, cv2.CC_STAT_AREA]
        )

        x, y, w, h, area = stats[best]

        if area < 300:
            return [], None

        detection = Detection(
            class_id=0,
            class_name="blue block",
            confidence=1.0,
            bbox_xyxy=(
                float(x),
                float(y),
                float(x+w),
                float(y+h)
            )
        )

        return [detection], None

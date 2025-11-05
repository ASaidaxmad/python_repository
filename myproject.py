import argparse
from pathlib import Path

import cv2
import numpy as np


def segment_image_kmeans(
    image_path: str,
    k: int = 3,
    target_size: tuple[int, int] | None = (400, 400),
    attempts: int = 10,
    epsilon: float = 0.2,
    max_iter: int = 100,
    show: bool = True,
    save_path: str | None = None,
):
    """Segment an image by color using K-means clustering."""
    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        raise FileNotFoundError(f"Unable to open image: {image_path}")

    if target_size is not None:
        img_bgr = cv2.resize(img_bgr, target_size)

    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    pixel_values = img_rgb.reshape((-1, 3)).astype(np.float32)

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, max_iter, epsilon)
    _compactness, labels, centers = cv2.kmeans(
        pixel_values,
        k,
        None,
        criteria,
        attempts,
        cv2.KMEANS_RANDOM_CENTERS,
    )

    centers = np.uint8(centers)
    clustered_pixels = centers[labels.flatten()]
    segmented_rgb = clustered_pixels.reshape(img_rgb.shape)
    segmented_bgr = cv2.cvtColor(segmented_rgb, cv2.COLOR_RGB2BGR)

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(save_path, segmented_bgr)

    if show:
        cv2.imshow("Asl rasm", img_bgr)
        cv2.imshow(f"{k} segmentli rasm", segmented_bgr)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    return img_bgr, segmented_bgr


def main():
    parser = argparse.ArgumentParser(description="Segment an image using K-means.")
    parser.add_argument("image_path", help="Path to the source image file.")
    parser.add_argument(
        "-k",
        "--clusters",
        type=int,
        default=5,
        help="Number of color clusters to find (default: 5).",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Skip displaying the original and segmented images.",
    )
    parser.add_argument(
        "-o",
        "--output",
        default="segmentlangan_rasm.jpg",
        help="File path to write the segmented image (default: segmentlangan_rasm.jpg).",
    )
    parser.add_argument(
        "--no-resize",
        action="store_true",
        help="Disable resizing; use the original image resolution.",
    )

    args = parser.parse_args()
    target_size = None if args.no_resize else (400, 400)

    segment_image_kmeans(
        args.image_path,
        k=max(args.clusters, 1),
        target_size=target_size,
        show=not args.no_show,
        save_path=args.output,
    )


if __name__ == "__main__":
    main()
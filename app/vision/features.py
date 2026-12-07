import numpy as np
from skimage.feature import hog

def extract_hog_features(preprocessed_face_150x150):
    """
    Step 3 Features:
    HOG (8x8 cells, 2x2 blocks, 8 bins, L2 normalization) via skimage.
    Input: 150x150 single-channel uint8 or float preprocessed face image.
    Output: 1D numpy float array of length 9248.
    """
    if preprocessed_face_150x150 is None:
        return None

    if len(preprocessed_face_150x150.shape) == 3:
        preprocessed_face_150x150 = preprocessed_face_150x150[:, :, 0]

    features = hog(
        preprocessed_face_150x150,
        orientations=8,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm='L2',
        visualize=False,
        channel_axis=None
    )
    return features.astype(np.float32)

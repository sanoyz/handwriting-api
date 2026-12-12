import numpy as np
import torch
from skimage.feature import hog

class OptimizedInferenceConfig:
    STROKE_FEATURES = [
        'x', 'y', 'dx', 'dy', 'dt', 'vx', 'vy',
        'curvature', 'pressure', 'stroke_length',
        'start_end_dx', 'start_end_dy'
    ]
    AGGREGATE_FEATURES = [
        'total_duration_ms', 'total_distance', 'average_velocity',
        'bounding_box_width', 'bounding_box_height', 'num_strokes',
        'diacritic_temporal_delta_ms'
    ]

    D_MODEL = 384
    MAX_LEN = 150
    NUM_HEADS = 6
    DROPOUT = 0.4
    VOCAB_SIZE = 235

    # Custom Transformer Settings
    CUSTOM_TRANSFORMER_D_MODEL = 512
    CUSTOM_TRANSFORMER_NUM_HEADS = 8
    CUSTOM_TRANSFORMER_NUM_LAYERS = 4
    CUSTOM_TRANSFORMER_FF_DIM = 1024

    # Positional Encoding Settings (NEWLY ADDED)
    USE_POSITIONAL_ENCODING = True
    PE_TYPE = 'sinusoidal_2d'
    PE_DROPOUT = 0.1
    MAX_RELATIVE_DISTANCE = 50

    # Image Parameters
    IMG_SIZE = 112
    HOG_ORIENTATIONS = 9
    HOG_PIXELS_PER_CELL = (8, 8)
    HOG_CELLS_PER_BLOCK = (2, 2)

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def __init__(self):
        self.EXPECTED_HOG_SIZE = self.calculate_expected_hog_size()

    def calculate_expected_hog_size(self):
        dummy_img = np.zeros((self.IMG_SIZE, self.IMG_SIZE))
        hog_feat = hog(dummy_img,
                       orientations=self.HOG_ORIENTATIONS,
                       pixels_per_cell=self.HOG_PIXELS_PER_CELL,
                       cells_per_block=self.HOG_CELLS_PER_BLOCK,
                       block_norm='L2-Hys')
        return len(hog_feat)
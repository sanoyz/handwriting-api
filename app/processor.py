import numpy as np
import cv2
from scipy.ndimage import gaussian_filter1d, gaussian_filter
from skimage.feature import hog

class OptimizedInferenceDataProcessor:
    def __init__(self, config):
        self.config = config
        self.min_points = 3

    def normalize_coordinates(self, strokes):
        """Enhanced coordinate normalization matching training"""
        if not strokes or all(len(stroke) == 0 for stroke in strokes):
            return strokes

        all_points = []
        for stroke in strokes:
            for point in stroke:
                all_points.append((point['x'], point['y']))

        xs = [p[0] for p in all_points]
        ys = [p[1] for p in all_points]

        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)

        # Enhanced padding matching training
        pad_x = max((max_x - min_x) * 0.15, 0.15)
        pad_y = max((max_y - min_y) * 0.15, 0.15)

        min_x -= pad_x
        max_x += pad_x
        min_y -= pad_y
        max_y += pad_y

        # Ensure non-zero range
        if max_x - min_x < 0.001:
            max_x = min_x + 1.0
        if max_y - min_y < 0.001:
            max_y = min_y + 1.0

        normalized_strokes = []
        for stroke in strokes:
            normalized_stroke = []
            for point in stroke:
                normalized_point = point.copy()
                normalized_point['x'] = (point['x'] - min_x) / (max_x - min_x)
                normalized_point['y'] = (point['y'] - min_y) / (max_y - min_y)
                normalized_stroke.append(normalized_point)
            normalized_strokes.append(normalized_stroke)

        return normalized_strokes

    def process_stroke(self, stroke):
        """Enhanced stroke processing matching training"""
        if len(stroke) < self.min_points:
            return None

        # Extract raw points
        points = np.zeros((len(stroke), 3))
        for i, p in enumerate(stroke):
            points[i, 0] = p['x']
            points[i, 1] = p['y']
            points[i, 2] = p['timestamp']

        # Enhanced smoothing matching training
        x = gaussian_filter1d(points[:, 0], sigma=2.0)
        y = gaussian_filter1d(points[:, 1], sigma=2.0)
        t = points[:, 2]

        # Calculate derivatives
        dx = np.diff(x, prepend=x[0])
        dy = np.diff(y, prepend=y[0])
        dt = np.diff(t, prepend=t[0]) / 1000.0

        # Calculate velocities with enhanced stability
        dt_nonzero = np.where(dt == 0, 1e-8, dt)
        vx = dx / dt_nonzero
        vy = dy / dt_nonzero

        # Enhanced curvature calculation
        ddx = np.diff(dx, prepend=dx[0])
        ddy = np.diff(dy, prepend=dy[0])
        curvature = (dx * ddy - dy * ddx) / (np.power(dx**2 + dy**2, 1.5) + 1e-8)

        # Stroke length
        stroke_length = np.sum(np.sqrt(dx**2 + dy**2))

        # Enhanced features matching training
        features = {
            'x': x.astype(np.float32),
            'y': y.astype(np.float32),
            'dx': dx.astype(np.float32),
            'dy': dy.astype(np.float32),
            'dt': dt.astype(np.float32),
            'vx': vx.astype(np.float32),
            'vy': vy.astype(np.float32),
            'curvature': curvature.astype(np.float32),
            'pressure': np.ones_like(x, dtype=np.float32) * 0.5,
            'stroke_length': np.full_like(x, stroke_length, dtype=np.float32),
            'start_end_dx': np.full_like(x, x[-1] - x[0], dtype=np.float32),
            'start_end_dy': np.full_like(x, y[-1] - y[0], dtype=np.float32)
        }

        return features

    def strokes_to_image(self, strokes, img_size=112):
        """Enhanced image generation matching training"""
        if not strokes or all(len(stroke) == 0 for stroke in strokes):
            return np.zeros((img_size, img_size, 3), dtype=np.uint8)

        # Collect all points
        all_points = []
        for stroke in strokes:
            for point in stroke:
                all_points.append((point['x'], point['y']))

        if not all_points:
            return np.zeros((img_size, img_size, 3), dtype=np.uint8)

        # Calculate bounds with enhanced padding
        xs = [p[0] for p in all_points]
        ys = [p[1] for p in all_points]

        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)

        # Enhanced padding matching training
        pad_x = max((max_x - min_x) * 0.2, 0.2)
        pad_y = max((max_y - min_y) * 0.2, 0.2)

        min_x -= pad_x
        max_x += pad_x
        min_y -= pad_y
        max_y += pad_y

        # Ensure non-zero range
        if max_x - min_x < 0.001:
            max_x = min_x + 1.0
        if max_y - min_y < 0.001:
            max_y = min_y + 1.0

        # Create image with enhanced rendering
        img = np.zeros((img_size, img_size, 3), dtype=np.uint8)

        # Draw strokes with enhanced thickness
        for stroke in strokes:
            if len(stroke) < 2:
                continue

            points = []
            for point in stroke:
                x = int((point['x'] - min_x) / (max_x - min_x) * (img_size - 1))
                y = int((point['y'] - min_y) / (max_y - min_y) * (img_size - 1))
                points.append((x, y))

            # Enhanced polyline drawing
            for i in range(len(points) - 1):
                cv2.line(img, points[i], points[i+1], (255, 255, 255), 3)

        # Enhanced blur matching training
        img = gaussian_filter(img, sigma=1.0)
        return img

    def extract_spatial_features(self, strokes):
        """OPTIMIZED spatial feature extraction - ONLY HOG + Image"""
        img = self.strokes_to_image(strokes, self.config.IMG_SIZE)

        # Convert to grayscale for HOG
        gray_img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

        # Enhanced resizing with interpolation matching training
        if gray_img.shape != (self.config.IMG_SIZE, self.config.IMG_SIZE):
            gray_img = cv2.resize(gray_img, (self.config.IMG_SIZE, self.config.IMG_SIZE), 
                                interpolation=cv2.INTER_AREA)

        # Enhanced HOG features matching training exactly
        hog_feat = hog(
            gray_img,
            orientations=self.config.HOG_ORIENTATIONS,
            pixels_per_cell=self.config.HOG_PIXELS_PER_CELL,
            cells_per_block=self.config.HOG_CELLS_PER_BLOCK,
            block_norm='L2-Hys',
            feature_vector=True
        ).astype(np.float32)

        # Enhanced image normalization
        image_normalized = img.astype(np.float32) / 255.0

        return {
            'hog': hog_feat,
            'image': image_normalized
        }

    def validate_feature_sizes(self, spatial_feat):
        """OPTIMIZED feature validation - ONLY HOG"""
        # HOG features - ensure exact match
        expected_hog_size = self.config.EXPECTED_HOG_SIZE
        actual_hog_size = spatial_feat['hog'].shape[0]

        if actual_hog_size != expected_hog_size:
            print(f"HOG size mismatch: expected {expected_hog_size}, got {actual_hog_size}")
            if actual_hog_size < expected_hog_size:
                padded = np.zeros(expected_hog_size, dtype=np.float32)
                padded[:actual_hog_size] = spatial_feat['hog']
                spatial_feat['hog'] = padded
            else:
                spatial_feat['hog'] = spatial_feat['hog'][:expected_hog_size]

        return spatial_feat

    def process_sample(self, sample_data):
        """OPTIMIZED sample processing - no aggregate features"""
        try:
            if 'strokes' not in sample_data or not sample_data['strokes']:
                return None

            # Enhanced normalization
            normalized_strokes = self.normalize_coordinates(sample_data['strokes'])

            # Process temporal features
            stroke_features = []
            valid_strokes = []

            for stroke in normalized_strokes:
                try:
                    sf = self.process_stroke(stroke)
                    if sf is not None:
                        stroke_features.append(sf)
                        valid_strokes.append(stroke)
                except Exception as e:
                    continue

            if not stroke_features:
                return None

            # Enhanced temporal features with proper padding
            max_len = self.config.MAX_LEN
            temporal_feat = np.zeros((len(self.config.STROKE_FEATURES), max_len), dtype=np.float32)

            all_feat_values = []
            for feat_name in self.config.STROKE_FEATURES:
                feat_values = np.concatenate([sf[feat_name] for sf in stroke_features])
                all_feat_values.append(feat_values)

            # Enhanced padding strategy
            for i, feat_values in enumerate(all_feat_values):
                feat_values = feat_values[:max_len]
                temporal_feat[i, :len(feat_values)] = feat_values

            # Process OPTIMIZED spatial features (only HOG + image)
            spatial_feat = self.extract_spatial_features(valid_strokes)

            # Enhanced validation
            spatial_feat = self.validate_feature_sizes(spatial_feat)

            result = {
                'temporal': temporal_feat,
                'spatial': spatial_feat
            }

            return result

        except Exception as e:
            print(f"Error processing sample: {str(e)}")
            return None
import numpy as np
import cv2
from scipy.ndimage import gaussian_filter1d, gaussian_filter
from skimage.feature import hog

class OptimizedInferenceDataProcessor:
    def __init__(self, config):
        self.config = config
        self.min_points = 3

    def normalize_coordinates(self, strokes):
        if not strokes or all(len(stroke) == 0 for stroke in strokes): return strokes
        all_points = [(p['x'], p['y']) for stroke in strokes for p in stroke]
        xs, ys = [p[0] for p in all_points], [p[1] for p in all_points]
        min_x, max_x, min_y, max_y = min(xs), max(xs), min(ys), max(ys)
        pad_x, pad_y = max((max_x - min_x) * 0.15, 0.15), max((max_y - min_y) * 0.15, 0.15)
        min_x, max_x, min_y, max_y = min_x - pad_x, max_x + pad_x, min_y - pad_y, max_y + pad_y
        if max_x - min_x < 0.001: max_x = min_x + 1.0
        if max_y - min_y < 0.001: max_y = min_y + 1.0

        normalized_strokes = []
        for stroke in strokes:
            normalized_stroke = []
            for point in stroke:
                np_pt = point.copy()
                np_pt['x'] = (point['x'] - min_x) / (max_x - min_x)
                np_pt['y'] = (point['y'] - min_y) / (max_y - min_y)
                normalized_stroke.append(np_pt)
            normalized_strokes.append(normalized_stroke)
        return normalized_strokes

    def process_stroke(self, stroke):
        if len(stroke) < self.min_points: return None
        points = np.zeros((len(stroke), 3))
        for i, p in enumerate(stroke):
            points[i] = [p['x'], p['y'], p['timestamp']]

        x = gaussian_filter1d(points[:, 0], sigma=1.5)
        y = gaussian_filter1d(points[:, 1], sigma=1.5)
        t = points[:, 2]

        dx, dy = np.diff(x, prepend=x[0]), np.diff(y, prepend=y[0])
        dt = np.diff(t, prepend=t[0]) / 1000.0

        dt_nonzero = np.where(dt == 0, 1e-6, dt)
        vx, vy = dx / dt_nonzero, dy / dt_nonzero

        ddx, ddy = np.diff(dx, prepend=dx[0]), np.diff(dy, prepend=dy[0])
        curvature = (dx * ddy - dy * ddx) / (np.power(dx**2 + dy**2, 1.5) + 1e-6)
        stroke_length = np.sum(np.sqrt(dx**2 + dy**2))

        return {
            'x': x.astype(np.float32), 'y': y.astype(np.float32),
            'dx': dx.astype(np.float32), 'dy': dy.astype(np.float32),
            'dt': dt.astype(np.float32), 'vx': vx.astype(np.float32), 'vy': vy.astype(np.float32),
            'curvature': curvature.astype(np.float32),
            'pressure': np.ones_like(x, dtype=np.float32),
            'stroke_length': np.full_like(x, stroke_length, dtype=np.float32),
            'start_end_dx': np.full_like(x, x[-1] - x[0], dtype=np.float32),
            'start_end_dy': np.full_like(x, y[-1] - y[0], dtype=np.float32)
        }

    def strokes_to_image(self, strokes, img_size=112):
        if not strokes or all(len(stroke) == 0 for stroke in strokes): return np.zeros((img_size, img_size, 3), dtype=np.uint8)
        all_points = [(p['x'], p['y']) for stroke in strokes for p in stroke]
        if not all_points: return np.zeros((img_size, img_size, 3), dtype=np.uint8)
        
        xs, ys = [p[0] for p in all_points], [p[1] for p in all_points]
        min_x, max_x, min_y, max_y = min(xs), max(xs), min(ys), max(ys)
        pad_x, pad_y = max((max_x - min_x) * 0.1, 0.1), max((max_y - min_y) * 0.1, 0.1)
        min_x, max_x, min_y, max_y = min_x - pad_x, max_x + pad_x, min_y - pad_y, max_y + pad_y
        if max_x - min_x < 0.001: max_x = min_x + 1.0
        if max_y - min_y < 0.001: max_y = min_y + 1.0

        img = np.zeros((img_size, img_size, 3), dtype=np.uint8)
        for stroke in strokes:
            if len(stroke) < 2: continue
            points = [(int((p['x'] - min_x) / (max_x - min_x) * (img_size - 1)), 
                       int((p['y'] - min_y) / (max_y - min_y) * (img_size - 1))) for p in stroke]
            for i in range(len(points) - 1):
                cv2.line(img, points[i], points[i+1], (255, 255, 255), 2)

        return gaussian_filter(img, sigma=0.5)

    def extract_spatial_features(self, strokes):
        img = self.strokes_to_image(strokes, self.config.IMG_SIZE)
        gray_img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        if gray_img.shape != (self.config.IMG_SIZE, self.config.IMG_SIZE):
            gray_img = cv2.resize(gray_img, (self.config.IMG_SIZE, self.config.IMG_SIZE))

        # HOG
        hog_feat = hog(gray_img, orientations=9, pixels_per_cell=(8,8), 
                       cells_per_block=(2,2), block_norm='L2-Hys').astype(np.float32)

        # Zoning
        zone_size = 8
        zone_h, zone_w = self.config.IMG_SIZE // zone_size, self.config.IMG_SIZE // zone_size
        zones = [gray_img[i*zone_h:(i+1)*zone_h, j*zone_w:(j+1)*zone_w].mean() / 255.0 
                 for i in range(zone_size) for j in range(zone_size)]
        zoning_feat = np.array(zones, dtype=np.float32)

        # Moments
        moments = cv2.moments(gray_img)
        moment_feat = np.array([moments['m00'], moments['m10'], moments['m01'],
                                moments['mu20'], moments['mu11'], moments['mu02']], dtype=np.float32)

        return {
            'hog': hog_feat, 'zoning': zoning_feat, 'moments': moment_feat,
            'image': img.astype(np.float32) / 255.0
        }

    def process_sample(self, sample_data):
        try:
            if 'strokes' not in sample_data or not sample_data['strokes']: return None
            normalized_strokes = self.normalize_coordinates(sample_data['strokes'])

            stroke_features, valid_strokes = [], []
            for stroke in normalized_strokes:
                sf = self.process_stroke(stroke)
                if sf is not None:
                    stroke_features.append(sf)
                    valid_strokes.append(stroke)

            if not stroke_features: return None

            # Aggregate features
            agg_feat = np.array([
                sum([sf['dt'].sum() * 1000 for sf in stroke_features]),
                sum([sf['stroke_length'][0] for sf in stroke_features]),
                sum([sf['stroke_length'][0] for sf in stroke_features]) / (sum([sf['dt'].sum() for sf in stroke_features]) / 1000 + 1e-6),
                np.concatenate([sf['x'] for sf in stroke_features]).max() - np.concatenate([sf['x'] for sf in stroke_features]).min(),
                np.concatenate([sf['y'] for sf in stroke_features]).max() - np.concatenate([sf['y'] for sf in stroke_features]).min(),
                len(stroke_features),
                0
            ], dtype=np.float32)

            # Temporal features padding
            max_len = self.config.MAX_LEN
            temporal_feat = np.zeros((len(self.config.STROKE_FEATURES), max_len), dtype=np.float32)
            for i, feat_name in enumerate(self.config.STROKE_FEATURES):
                feat_values = np.concatenate([sf[feat_name] for sf in stroke_features])[:max_len]
                temporal_feat[i, :len(feat_values)] = feat_values

            spatial_feat = self.extract_spatial_features(valid_strokes)

            return {'temporal': temporal_feat, 'aggregate': agg_feat, 'spatial': spatial_feat}
        except Exception as e:
            print(f"Error processing sample: {e}")
            return None
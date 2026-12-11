import math
import statistics

class CharacterStrokeSeparator:
    def __init__(self):
        self.character_groups = []
        self.recognized_chars = []
        self.word_metrics = {}

    def _cluster_characters(self, all_strokes):
        """Separate strokes into individual characters using spatial-temporal clustering"""
        if not all_strokes:
            return 0, []

        # Step 1: Compute stroke features
        stroke_info = []
        for stroke in all_strokes:
            if not stroke:
                continue
            xs = [p['x'] for p in stroke]
            ys = [p['y'] for p in stroke]
            timestamps = [p['timestamp'] for p in stroke]
            start_t = timestamps[0]
            end_t = timestamps[-1]
            cx = (min(xs) + max(xs)) / 2
            cy = (min(ys) + max(ys)) / 2
            stroke_info.append({
                "min_x": min(xs), "max_x": max(xs),
                "min_y": min(ys), "max_y": max(ys),
                "center": (cx, cy),
                "start_time": start_t,
                "end_time": end_t,
                "stroke_data": stroke
            })

        # Step 2: Sort by horizontal position
        stroke_info.sort(key=lambda s: s["min_x"])

        # Step 3: Adaptive thresholds
        widths = [s["max_x"] - s["min_x"] for s in stroke_info]
        durations = [s["end_time"] - s["start_time"] for s in stroke_info]
        avg_width = sum(widths) / len(widths) if widths else 0.1
        median_dur = statistics.median(durations) if durations else 1000

        spatial_thr = avg_width * 1.3
        temporal_thr = median_dur * 2.2

        # Step 4: Combine spatial + temporal cues
        groups = []
        if stroke_info:
            current_group = [stroke_info[0]]

            for i in range(1, len(stroke_info)):
                prev = stroke_info[i - 1]
                curr = stroke_info[i]

                # Spatial distance between centers
                dist_x = abs(curr["center"][0] - prev["center"][0])
                dist_y = abs(curr["center"][1] - prev["center"][1])
                space_gap = math.sqrt(dist_x**2 + (0.5 * dist_y)**2)

                # Temporal gap
                time_gap = curr["start_time"] - prev["end_time"]

                # Normalize
                norm_space = space_gap / spatial_thr if spatial_thr > 0 else 1
                norm_time = time_gap / temporal_thr if temporal_thr > 0 else 1

                # Combined distance score (weighted)
                combined_score = 0.6 * norm_space + 0.4 * norm_time

                if combined_score > 1.0:
                    groups.append(current_group)
                    current_group = [curr]
                else:
                    current_group.append(curr)

            groups.append(current_group)
        
        return len(groups), groups

    def separate_characters(self, all_strokes):
        """Main method to separate strokes into characters"""
        char_count, groups = self._cluster_characters(all_strokes)
        self.character_groups = groups
        return char_count, groups

    def get_character_strokes(self, group_index):
        """Get strokes for a specific character group"""
        if 0 <= group_index < len(self.character_groups):
            return [stroke["stroke_data"] for stroke in self.character_groups[group_index]]
        return []
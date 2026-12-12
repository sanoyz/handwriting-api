import torch
import statistics
import traceback
from .separator import CharacterStrokeSeparator

class SimplifiedRecognitionSystem:
    def __init__(self, char_model, char_processor, idx_to_char, config):
        self.char_model = char_model
        self.char_processor = char_processor
        self.idx_to_char = idx_to_char
        self.config = config
        self.stroke_separator = CharacterStrokeSeparator()
        
    def recognize_word(self, all_strokes):
        char_count, groups = self.stroke_separator.separate_characters(all_strokes)
        if char_count == 0: return "", [], {}
        
        char_results = []
        for i in range(char_count):
            char_strokes = self.stroke_separator.get_character_strokes(i)
            if char_strokes:
                char_pred, char_confidence = self.recognize_character(char_strokes)
                char_results.append({
                    'character': char_pred, 'confidence': char_confidence,
                    'position': i, 'stroke_count': len(char_strokes)
                })
        
        final_word = ''.join([char['character'] for char in char_results])
        word_confidence = statistics.mean([char['confidence'] for char in char_results]) if char_results else 0.0
        metrics = self.calculate_metrics(char_results, final_word, word_confidence)
        return final_word, char_results, metrics
    
    def recognize_character(self, char_strokes):
        try:
            processed = self.char_processor.process_sample({'strokes': char_strokes})
            if processed is None: return "?", 0.0
            
            inputs = {
                'temporal': torch.from_numpy(processed['temporal']).unsqueeze(0),
                'spatial_hog': torch.from_numpy(processed['spatial']['hog']).unsqueeze(0),
                'spatial_zoning': torch.from_numpy(processed['spatial']['zoning']).unsqueeze(0),
                'spatial_moments': torch.from_numpy(processed['spatial']['moments']).unsqueeze(0),
                'aggregate': torch.from_numpy(processed['aggregate']).unsqueeze(0),
                'image': torch.from_numpy(processed['spatial']['image']).permute(2, 0, 1).unsqueeze(0).float()
            }
            
            with torch.no_grad():
                logits = self.char_model(inputs)
                probabilities = torch.softmax(logits, dim=1)
                predicted_idx = torch.argmax(probabilities, dim=1).item()
                confidence = probabilities[0, predicted_idx].item()
                
            predicted_char = self.idx_to_char.get(predicted_idx, "?")
            return predicted_char, confidence
            
        except Exception as e:
            print(f"❌ ERROR IN CHARACTER RECOGNITION: {e}")
            traceback.print_exc()
            return "?", 0.0
    
    def calculate_metrics(self, char_results, final_word, word_confidence):
        metrics = {}
        char_confidences = [char['confidence'] for char in char_results]
        metrics['char_avg_confidence'] = sum(char_confidences) / len(char_confidences) if char_confidences else 0
        metrics['char_min_confidence'] = min(char_confidences) if char_confidences else 0
        metrics['char_max_confidence'] = max(char_confidences) if char_confidences else 0
        metrics['word_confidence'] = word_confidence
        metrics['word_length'] = len(final_word)
        metrics['total_strokes'] = sum(char['stroke_count'] for char in char_results)
        metrics['quality_score'] = (metrics['char_avg_confidence'] * 0.6 + (1 - min(1, metrics['char_max_confidence'] - metrics['char_min_confidence'])) * 0.4)
        metrics['method'] = 'character_based'
        return metrics
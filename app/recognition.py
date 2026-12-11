import torch
import statistics
from .separator import CharacterStrokeSeparator

class SimplifiedRecognitionSystem:
    def __init__(self, char_model, char_processor, idx_to_char, config):
        self.char_model = char_model
        self.char_processor = char_processor
        self.idx_to_char = idx_to_char
        self.config = config
        self.stroke_separator = CharacterStrokeSeparator()
        
    def recognize_word(self, all_strokes):
        """Perform character recognition and form word from characters"""
        # Step 1: Separate strokes into characters
        char_count, groups = self.stroke_separator.separate_characters(all_strokes)
        
        if char_count == 0:
            return "", [], {}
        
        # Step 2: Character-level recognition
        char_results = []
        
        for i in range(char_count):
            char_strokes = self.stroke_separator.get_character_strokes(i)
            if char_strokes:
                char_pred, char_confidence = self.recognize_character(char_strokes)
                char_results.append({
                    'character': char_pred,
                    'confidence': char_confidence,
                    'position': i,
                    'stroke_count': len(char_strokes)
                })
        
        # Step 3: Form word from characters (NO WORD MODEL)
        final_word = ''.join([char['character'] for char in char_results])
        word_confidence = statistics.mean([char['confidence'] for char in char_results]) if char_results else 0.0
        
        # Step 4: Calculate metrics
        metrics = self.calculate_metrics(char_results, final_word, word_confidence)
        
        return final_word, char_results, metrics
    
    def recognize_character(self, char_strokes):
        """Recognize single character with OPTIMIZED features"""
        try:
            sample_data = {'strokes': char_strokes}
            processed = self.char_processor.process_sample(sample_data)
            
            if processed is None:
                return "?", 0.0
            
            # Convert to tensors - OPTIMIZED VERSION
            temporal = torch.from_numpy(processed['temporal']).unsqueeze(0)
            
            # OPTIMIZED: Only HOG features (no zoning, moments, aggregate)
            spatial_hog = torch.from_numpy(processed['spatial']['hog']).unsqueeze(0)
            
            image = processed['spatial']['image']
            image = torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0).float()
            
            # OPTIMIZED inputs matching trained model
            inputs = {
                'temporal': temporal,
                'spatial_hog': spatial_hog,
                'image': image
            }
            
            # Run inference
            with torch.no_grad():
                logits = self.char_model(inputs)
                probabilities = torch.softmax(logits, dim=1)
                predicted_idx = torch.argmax(probabilities, dim=1).item()
                confidence = probabilities[0, predicted_idx].item()
                
            predicted_char = self.idx_to_char.get(predicted_idx, "?")
            
            return predicted_char, confidence
            
        except Exception as e:
            print(f"Error in character recognition: {e}")
            return "?", 0.0
    
    def calculate_metrics(self, char_results, final_word, word_confidence):
        """Calculate comprehensive metrics"""
        metrics = {}
        
        # Character-level metrics
        char_confidences = [char['confidence'] for char in char_results]
        metrics['char_avg_confidence'] = sum(char_confidences) / len(char_confidences) if char_confidences else 0
        metrics['char_min_confidence'] = min(char_confidences) if char_confidences else 0
        metrics['char_max_confidence'] = max(char_confidences) if char_confidences else 0
        
        # Word-level metrics
        metrics['word_confidence'] = word_confidence
        metrics['word_length'] = len(final_word)
        metrics['total_strokes'] = sum(char['stroke_count'] for char in char_results)
        
        # Quality score (simplified without word model)
        metrics['quality_score'] = (
            metrics['char_avg_confidence'] * 0.6 +
            (1 - min(1, metrics['char_max_confidence'] - metrics['char_min_confidence'])) * 0.4
        )
        
        # Recognition method (always character-based now)
        metrics['method'] = 'character_based'
        
        return metrics
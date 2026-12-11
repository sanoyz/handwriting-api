import torch
import torch.nn as nn
from transformers import T5EncoderModel
from torchvision import transforms

class OptimizedInferenceMultimodalCharacterRecognizer(nn.Module):
    def __init__(self, config, vocab_size):
        super().__init__()
        self.config = config
        self.device = config.DEVICE

        print("✅ Initializing OPTIMIZED inference model (matching trained model)")
        print("   - Removed: zoning, moments, aggregate features")
        print("   - Retained: temporal, HOG, spatial features")

        # Enhanced normalization matching training
        self.normalize = transforms.Compose([
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])

        # Temporal Encoder (EXACT MATCH)
        self.temporal_proj = nn.Sequential(
            nn.Linear(len(config.STROKE_FEATURES), 256),
            nn.ReLU(),
            nn.Dropout(config.DROPOUT),
            nn.LayerNorm(256),
            nn.Linear(256, 512),
            nn.ReLU(),
            nn.Dropout(config.DROPOUT),
            nn.LayerNorm(512)
        )

        # T5 encoder (frozen) - EXACT MATCH
        self.t5_encoder = T5EncoderModel.from_pretrained("t5-small")
        for param in self.t5_encoder.parameters():
            param.requires_grad = False

        self.t5_output_proj = nn.Sequential(
            nn.Linear(512, config.D_MODEL),
            nn.ReLU(),
            nn.Dropout(config.DROPOUT),
            nn.LayerNorm(config.D_MODEL)
        )

        # Spatial encoder (CNN) - EXACT MATCH
        self.spatial_encoder = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(256, config.D_MODEL)
        )

        # OPTIMIZED Feature Processors - ONLY HOG (critical feature)
        self.feature_processors = nn.ModuleDict({
            'hog': nn.Sequential(
                nn.Linear(config.EXPECTED_HOG_SIZE, 512),
                nn.ReLU(),
                nn.Dropout(config.DROPOUT),
                nn.LayerNorm(512),
                nn.Linear(512, config.D_MODEL)
            )
        })

        # CROSS-ATTENTION FUSION LAYER (OPTIMIZED - only 2 features)
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=config.D_MODEL,
            num_heads=config.NUM_HEADS,
            dropout=config.DROPOUT,
            batch_first=True
        )
        self.cross_attn_ln = nn.LayerNorm(config.D_MODEL)

        # Classifier - EXACT MATCH
        self.classifier = nn.Sequential(
            nn.LayerNorm(config.D_MODEL),
            nn.Dropout(config.DROPOUT),
            nn.Linear(config.D_MODEL, 512),
            nn.ReLU(),
            nn.Dropout(config.DROPOUT),
            nn.LayerNorm(512),
            nn.Linear(512, vocab_size)
        )

    def forward(self, batch):
        # Enhanced normalization matching training
        images = self.normalize(batch['image'].to(self.device))

        # Temporal processing - EXACT MATCH
        temporal = batch['temporal'].to(self.device)
        temporal = temporal.permute(2, 0, 1)  # [seq_len, batch, features]

        # Project to T5 input dimension
        temporal = self.temporal_proj(temporal)

        # Pass through T5 encoder
        t5_outputs = self.t5_encoder(inputs_embeds=temporal)
        temporal_embed = t5_outputs.last_hidden_state.mean(dim=0)  # [batch, 512]
        temporal_embed = self.t5_output_proj(temporal_embed)  # [batch, D_MODEL]

        # Spatial processing
        spatial_embed = self.spatial_encoder(images)  # [batch, D_MODEL]

        # Process HOG features ONLY (critical feature)
        hog_input = batch['spatial_hog'].to(self.device)
        hog_input = (hog_input - hog_input.mean()) / (hog_input.std() + 1e-6)
        hog_embed = self.feature_processors['hog'](hog_input)

        # --- OPTIMIZED CROSS-ATTENTION FUSION BLOCK ---
        # Query: Image features
        query = spatial_embed.unsqueeze(1)  # [batch_size, 1, D_MODEL]

        # Context: Only 2 features now (reduced from 5)
        context = torch.stack([
            temporal_embed,
            hog_embed
        ], dim=1)  # [batch_size, 2, D_MODEL]

        # Apply Cross-Attention
        fused, attention_weights = self.cross_attention(
            query=query,       # Image [batch_size, 1, D_MODEL]
            key=context,       # Other features [batch_size, 2, D_MODEL]
            value=context      # Other features [batch_size, 2, D_MODEL]
        )

        # Residual connection and layer norm
        fused = self.cross_attn_ln(fused + query)
        fused = fused.squeeze(1)  # [batch_size, D_MODEL]

        # Classification
        logits = self.classifier(fused)  # [batch, VOCAB_SIZE]

        return logits
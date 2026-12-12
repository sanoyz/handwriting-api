import torch
import torch.nn as nn
from torchvision import transforms

# ===== Custom Transformer Modules =====
class LearnedPositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=150, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        self.pe = nn.Parameter(torch.zeros(1, max_len, d_model))
        nn.init.normal_(self.pe, mean=0.0, std=0.02)

    def forward(self, x):
        if x.dim() == 3:
            seq_len = x.size(0)
            pe = self.pe[:, :seq_len, :].transpose(0, 1)
            x = x + pe
        return self.dropout(x)

class CustomTransformerEncoderLayer(nn.Module):
    def __init__(self, d_model, nhead, dim_feedforward=1024, dropout=0.1):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout2 = nn.Dropout(dropout)
        self.activation = nn.ReLU()

    def forward(self, src):
        src2, _ = self.self_attn(src, src, src)
        src = src + self.dropout1(src2)
        src = self.norm1(src)
        
        src2 = self.linear2(self.dropout(self.activation(self.linear1(src))))
        src = src + self.dropout2(src2)
        src = self.norm2(src)
        return src

class CustomTransformerEncoder(nn.Module):
    def __init__(self, d_model, nhead, num_layers, dim_feedforward=1024, dropout=0.1):
        super().__init__()
        self.layers = nn.ModuleList([
            CustomTransformerEncoderLayer(d_model, nhead, dim_feedforward, dropout)
            for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(d_model)
        
    def forward(self, src):
        output = src
        for layer in self.layers:
            output = layer(output)
        output = self.norm(output)
        return output

class CustomTemporalTransformer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        
        self.input_proj = nn.Sequential(
            nn.Linear(len(config.STROKE_FEATURES), config.CUSTOM_TRANSFORMER_D_MODEL // 2),
            nn.ReLU(),
            nn.Dropout(config.DROPOUT),
            nn.LayerNorm(config.CUSTOM_TRANSFORMER_D_MODEL // 2),
            nn.Linear(config.CUSTOM_TRANSFORMER_D_MODEL // 2, config.CUSTOM_TRANSFORMER_D_MODEL),
            nn.ReLU(),
            nn.Dropout(config.DROPOUT),
            nn.LayerNorm(config.CUSTOM_TRANSFORMER_D_MODEL)
        )
        
        self.positional_encoding = LearnedPositionalEncoding(
            d_model=config.CUSTOM_TRANSFORMER_D_MODEL,
            max_len=config.MAX_LEN,
            dropout=0.1
        )
        
        self.transformer = CustomTransformerEncoder(
            d_model=config.CUSTOM_TRANSFORMER_D_MODEL,
            nhead=config.CUSTOM_TRANSFORMER_NUM_HEADS,
            num_layers=config.CUSTOM_TRANSFORMER_NUM_LAYERS,
            dim_feedforward=config.CUSTOM_TRANSFORMER_FF_DIM,
            dropout=config.DROPOUT
        )
        
        self.output_proj = nn.Sequential(
            nn.Linear(config.CUSTOM_TRANSFORMER_D_MODEL, config.D_MODEL),
            nn.ReLU(),
            nn.Dropout(config.DROPOUT),
            nn.LayerNorm(config.D_MODEL)
        )
        
    def forward(self, temporal_features):
        x = self.input_proj(temporal_features)
        x = self.positional_encoding(x)
        x = x.transpose(0, 1) 
        x = self.transformer(x)
        x = x.mean(dim=1) 
        x = self.output_proj(x)
        return x

# ===== Main Model =====
class OptimizedInferenceMultimodalCharacterRecognizer(nn.Module):
    def __init__(self, config, vocab_size):
        super().__init__()
        self.config = config
        self.device = config.DEVICE

        self.normalize = transforms.Compose([
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])

        # Replace T5 with Custom Transformer
        self.custom_temporal_transformer = CustomTemporalTransformer(config).to(self.device)

        # Spatial encoder (CNN)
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
        ).to(self.device)

        # Feature Processors
        self.feature_processors = nn.ModuleDict({
            'hog': nn.Sequential(
                nn.Linear(config.EXPECTED_HOG_SIZE, 512),
                nn.ReLU(),
                nn.Dropout(config.DROPOUT),
                nn.LayerNorm(512),
                nn.Linear(512, config.D_MODEL)
            ),
            'zoning': nn.Sequential(
                nn.Linear(64, 128),
                nn.ReLU(),
                nn.Dropout(config.DROPOUT),
                nn.LayerNorm(128),
                nn.Linear(128, config.D_MODEL)
            ),
            'moments': nn.Sequential(
                nn.Linear(6, config.D_MODEL),
                nn.ReLU(),
                nn.Dropout(config.DROPOUT),
                nn.LayerNorm(config.D_MODEL)
            ),
            'aggregate': nn.Sequential(
                nn.Linear(len(config.AGGREGATE_FEATURES), 128),
                nn.ReLU(),
                nn.Dropout(config.DROPOUT),
                nn.LayerNorm(128),
                nn.Linear(128, config.D_MODEL)
            )
        }).to(self.device)

        self.cross_attention = nn.MultiheadAttention(
            embed_dim=config.D_MODEL,
            num_heads=config.NUM_HEADS,
            dropout=config.DROPOUT,
            batch_first=True
        ).to(self.device)
        self.cross_attn_ln = nn.LayerNorm(config.D_MODEL).to(self.device)

        self.classifier = nn.Sequential(
            nn.LayerNorm(config.D_MODEL),
            nn.Dropout(config.DROPOUT),
            nn.Linear(config.D_MODEL, 512),
            nn.ReLU(),
            nn.Dropout(config.DROPOUT),
            nn.LayerNorm(512),
            nn.Linear(512, vocab_size)
        ).to(self.device)

    def forward(self, batch):
        images = self.normalize(batch['image'].to(self.device))
        temporal = batch['temporal'].to(self.device).permute(2, 0, 1) 

        temporal_embed = self.custom_temporal_transformer(temporal)
        spatial_embed = self.spatial_encoder(images)

        hog_input = batch['spatial_hog'].to(self.device)
        hog_embed = self.feature_processors['hog']((hog_input - hog_input.mean()) / (hog_input.std() + 1e-6))

        zoning_input = batch['spatial_zoning'].to(self.device)
        zoning_embed = self.feature_processors['zoning']((zoning_input - zoning_input.mean()) / (zoning_input.std() + 1e-6))

        moments_input = batch['spatial_moments'].to(self.device)
        moments_embed = self.feature_processors['moments']((moments_input - moments_input.mean()) / (moments_input.std() + 1e-6))

        aggregate_input = batch['aggregate'].to(self.device)
        aggregate_embed = self.feature_processors['aggregate']((aggregate_input - aggregate_input.mean()) / (aggregate_input.std() + 1e-6))

        query = spatial_embed.unsqueeze(1)
        context = torch.stack([
            temporal_embed, hog_embed, zoning_embed, moments_embed, aggregate_embed
        ], dim=1)

        fused, _ = self.cross_attention(query=query, key=context, value=context)
        fused = self.cross_attn_ln(fused + query).squeeze(1)

        return self.classifier(fused)
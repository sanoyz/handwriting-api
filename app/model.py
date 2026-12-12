import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
import math

# ===== SQUEEZE-AND-EXCITATION BLOCKS =====
class SqueezeExcitationBlock(nn.Module):
    def __init__(self, in_channels, reduction_ratio=16):
        super().__init__()
        reduced_channels = max(1, in_channels // reduction_ratio)
        self.squeeze = nn.AdaptiveAvgPool2d(1)
        self.excitation = nn.Sequential(
            nn.Linear(in_channels, reduced_channels, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(reduced_channels, in_channels, bias=False),
            nn.Sigmoid()
        )
        
    def forward(self, x):
        batch_size, channels, _, _ = x.size()
        squeeze = self.squeeze(x).view(batch_size, channels)
        excitation = self.excitation(squeeze).view(batch_size, channels, 1, 1)
        return x * excitation.expand_as(x)

class SEEnhancedCNN(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1)
        self.se1 = SqueezeExcitationBlock(64)
        self.pool1 = nn.MaxPool2d(2)
        self.conv2 = nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1)
        self.se2 = SqueezeExcitationBlock(128)
        self.pool2 = nn.MaxPool2d(2)
        self.conv3 = nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1)
        self.se3 = SqueezeExcitationBlock(256)
        self.pool3 = nn.MaxPool2d(2)
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.flatten = nn.Flatten()
        self.output_proj = nn.Linear(256, config.D_MODEL)
        self.dropout = nn.Dropout(config.DROPOUT)
        
    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = self.se1(x)
        x = self.pool1(x)
        x = F.relu(self.conv2(x))
        x = self.se2(x)
        x = self.pool2(x)
        x = F.relu(self.conv3(x))
        x = self.se3(x)
        x = self.pool3(x)
        x = self.global_pool(x)
        x = self.flatten(x)
        x = self.dropout(x)
        return self.output_proj(x)

# ===== POSITIONAL ENCODING MODULES =====
class SinusoidalPositionalEncoding2D(nn.Module):
    def __init__(self, d_model=3, height=112, width=112, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(d_model, height, width)
        y_pos = torch.arange(height).float()
        x_pos = torch.arange(width).float()
        Y, X = torch.meshgrid(y_pos, x_pos, indexing='ij')
        for c in range(d_model):
            freq_h = 1.0 / (100 ** (c / d_model))
            freq_w = 1.0 / (100 ** ((c + 1) / d_model))
            if c % 2 == 0:
                pe[c] = torch.sin(freq_h * Y) * torch.sin(freq_w * X)
            else:
                pe[c] = torch.cos(freq_h * Y) * torch.cos(freq_w * X)
        pe = pe - pe.mean()
        pe = pe / (pe.std() + 1e-6)
        pe = pe * 0.1
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
        return self.dropout(x + self.pe.to(x.device))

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

class ModalityTypeEmbedding(nn.Module):
    def __init__(self, d_model, num_modalities=6, dropout=0.1):
        super().__init__()
        self.modality_embeddings = nn.Parameter(torch.randn(num_modalities, d_model) * 0.02)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x, modality_idx):
        modality_embedding = self.modality_embeddings[modality_idx]
        if x.dim() == 2:
            x = x + modality_embedding.unsqueeze(0)
        elif x.dim() == 3:
            x = x + modality_embedding.unsqueeze(0).unsqueeze(0)
        return self.dropout(x)

# ===== Custom Transformer Modules =====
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
        src2, attn_weights = self.self_attn(src, src, src)
        src = src + self.dropout1(src2)
        src = self.norm1(src)
        src2 = self.linear2(self.dropout(self.activation(self.linear1(src))))
        src = src + self.dropout2(src2)
        src = self.norm2(src)
        return src, attn_weights

class CustomTransformerEncoder(nn.Module):
    def __init__(self, d_model, nhead, num_layers, dim_feedforward=1024, dropout=0.1):
        super().__init__()
        self.layers = nn.ModuleList([
            CustomTransformerEncoderLayer(d_model, nhead, dim_feedforward, dropout)
            for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(d_model)
        
    def forward(self, src):
        all_attn_weights = []
        output = src
        for layer in self.layers:
            output, attn_weights = layer(output)
            all_attn_weights.append(attn_weights)
        output = self.norm(output)
        return output, all_attn_weights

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
            d_model=config.CUSTOM_TRANSFORMER_D_MODEL, max_len=config.MAX_LEN, dropout=config.PE_DROPOUT
        )
        self.transformer = CustomTransformerEncoder(
            d_model=config.CUSTOM_TRANSFORMER_D_MODEL, nhead=config.CUSTOM_TRANSFORMER_NUM_HEADS,
            num_layers=config.CUSTOM_TRANSFORMER_NUM_LAYERS, dim_feedforward=config.CUSTOM_TRANSFORMER_FF_DIM,
            dropout=config.DROPOUT
        )
        self.output_proj = nn.Sequential(
            nn.Linear(config.CUSTOM_TRANSFORMER_D_MODEL, config.D_MODEL),
            nn.ReLU(), nn.Dropout(config.DROPOUT), nn.LayerNorm(config.D_MODEL)
        )
        self._init_weights()
        
    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None: nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
                
    def forward(self, temporal_features):
        x = self.input_proj(temporal_features)
        x = self.positional_encoding(x)
        x = x.transpose(0, 1)
        x, attn_weights = self.transformer(x)
        x = x.mean(dim=1)
        x = self.output_proj(x)
        return x, attn_weights

# ===== Main Model =====
class OptimizedInferenceMultimodalCharacterRecognizer(nn.Module):
    def __init__(self, config, vocab_size):
        super().__init__()
        self.config = config
        self.device = config.DEVICE

        self.normalize = transforms.Compose([
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])

        self.img_positional_encoding = SinusoidalPositionalEncoding2D(
            d_model=3, height=config.IMG_SIZE, width=config.IMG_SIZE, dropout=config.PE_DROPOUT
        )
        self.modality_type_embedding = ModalityTypeEmbedding(
            d_model=config.D_MODEL, num_modalities=6, dropout=config.PE_DROPOUT
        )
        self.custom_temporal_transformer = CustomTemporalTransformer(config).to(self.device)
        self.spatial_encoder = SEEnhancedCNN(config).to(self.device)

        self.feature_processors = nn.ModuleDict({
            'hog': nn.Sequential(
                nn.Linear(config.EXPECTED_HOG_SIZE, 512), nn.ReLU(),
                nn.Dropout(config.DROPOUT), nn.LayerNorm(512), nn.Linear(512, config.D_MODEL)
            ),
            'zoning': nn.Sequential(
                nn.Linear(64, 128), nn.ReLU(),
                nn.Dropout(config.DROPOUT), nn.LayerNorm(128), nn.Linear(128, config.D_MODEL)
            ),
            'moments': nn.Sequential(
                nn.Linear(6, config.D_MODEL), nn.ReLU(),
                nn.Dropout(config.DROPOUT), nn.LayerNorm(config.D_MODEL)
            ),
            'aggregate': nn.Sequential(
                nn.Linear(len(config.AGGREGATE_FEATURES), 128), nn.ReLU(),
                nn.Dropout(config.DROPOUT), nn.LayerNorm(128), nn.Linear(128, config.D_MODEL)
            )
        }).to(self.device)

        self.cross_attention = nn.MultiheadAttention(
            embed_dim=config.D_MODEL, num_heads=config.NUM_HEADS,
            dropout=config.DROPOUT, batch_first=True
        ).to(self.device)
        self.cross_attn_ln = nn.LayerNorm(config.D_MODEL).to(self.device)

        self.classifier = nn.Sequential(
            nn.LayerNorm(config.D_MODEL), nn.Dropout(config.DROPOUT),
            nn.Linear(config.D_MODEL, 512), nn.ReLU(),
            nn.Dropout(config.DROPOUT), nn.LayerNorm(512), nn.Linear(512, vocab_size)
        ).to(self.device)
        self._init_weights()

    def _init_weights(self):
        for name, module in self.named_modules():
            if isinstance(module, nn.Linear):
                if 'classifier' in name:
                    nn.init.xavier_uniform_(module.weight)
                else:
                    nn.init.kaiming_uniform_(module.weight, nonlinearity='relu')
                if module.bias is not None: nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Conv2d):
                nn.init.kaiming_uniform_(module.weight, nonlinearity='relu')
                if module.bias is not None: nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, batch):
        images = self.normalize(batch['image'].to(self.device))
        images = self.img_positional_encoding(images)

        temporal = batch['temporal'].to(self.device).permute(2, 0, 1)
        temporal_embed, _ = self.custom_temporal_transformer(temporal)
        spatial_embed = self.spatial_encoder(images)

        hog_input = batch['spatial_hog'].to(self.device)
        hog_embed = self.feature_processors['hog']((hog_input - hog_input.mean()) / (hog_input.std() + 1e-6))

        zoning_input = batch['spatial_zoning'].to(self.device)
        zoning_embed = self.feature_processors['zoning']((zoning_input - zoning_input.mean()) / (zoning_input.std() + 1e-6))

        moments_input = batch['spatial_moments'].to(self.device)
        moments_embed = self.feature_processors['moments']((moments_input - moments_input.mean()) / (moments_input.std() + 1e-6))

        aggregate_input = batch['aggregate'].to(self.device)
        aggregate_embed = self.feature_processors['aggregate']((aggregate_input - aggregate_input.mean()) / (aggregate_input.std() + 1e-6))

        temporal_embed = self.modality_type_embedding(temporal_embed, modality_idx=0)
        spatial_embed = self.modality_type_embedding(spatial_embed, modality_idx=1)
        hog_embed = self.modality_type_embedding(hog_embed, modality_idx=2)
        zoning_embed = self.modality_type_embedding(zoning_embed, modality_idx=3)
        moments_embed = self.modality_type_embedding(moments_embed, modality_idx=4)
        aggregate_embed = self.modality_type_embedding(aggregate_embed, modality_idx=5)

        query = spatial_embed.unsqueeze(1)
        context = torch.stack([
            temporal_embed, hog_embed, zoning_embed, moments_embed, aggregate_embed
        ], dim=1)

        fused, _ = self.cross_attention(query=query, key=context, value=context)
        fused = self.cross_attn_ln(fused + query).squeeze(1)

        logits = self.classifier(fused)
        return logits
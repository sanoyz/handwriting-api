import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
import math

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
        b, c, _, _ = x.size()
        return x * self.excitation(self.squeeze(x).view(b, c)).view(b, c, 1, 1).expand_as(x)

class SEEnhancedCNN(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, 3, 1, 1); self.se1 = SqueezeExcitationBlock(64); self.pool1 = nn.MaxPool2d(2)
        self.conv2 = nn.Conv2d(64, 128, 3, 1, 1); self.se2 = SqueezeExcitationBlock(128); self.pool2 = nn.MaxPool2d(2)
        self.conv3 = nn.Conv2d(128, 256, 3, 1, 1); self.se3 = SqueezeExcitationBlock(256); self.pool3 = nn.MaxPool2d(2)
        self.global_pool = nn.AdaptiveAvgPool2d(1); self.flatten = nn.Flatten()
        self.output_proj = nn.Linear(256, config.D_MODEL); self.dropout = nn.Dropout(config.DROPOUT)
    def forward(self, x):
        x = self.pool1(self.se1(F.relu(self.conv1(x))))
        x = self.pool2(self.se2(F.relu(self.conv2(x))))
        x = self.pool3(self.se3(F.relu(self.conv3(x))))
        x = self.dropout(self.flatten(self.global_pool(x)))
        return self.output_proj(x)

class SinusoidalPositionalEncoding2D(nn.Module):
    def __init__(self, d_model=3, height=112, width=112, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(d_model, height, width)
        Y, X = torch.meshgrid(torch.arange(height).float(), torch.arange(width).float(), indexing='ij')
        for c in range(d_model):
            fh, fw = 1.0 / (100 ** (c / d_model)), 1.0 / (100 ** ((c + 1) / d_model))
            pe[c] = torch.sin(fh * Y) * torch.sin(fw * X) if c % 2 == 0 else torch.cos(fh * Y) * torch.cos(fw * X)
        pe = (pe - pe.mean()) / (pe.std() + 1e-6) * 0.1
        self.register_buffer('pe', pe.unsqueeze(0))
    def forward(self, x): return self.dropout(x + self.pe.to(x.device))

class LearnedPositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=150, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        self.pe = nn.Parameter(torch.zeros(1, max_len, d_model)); nn.init.normal_(self.pe, 0, 0.02)
    def forward(self, x):
        return self.dropout(x + self.pe[:, :x.size(0), :].transpose(0, 1))

class ModalityTypeEmbedding(nn.Module):
    def __init__(self, d_model, num_modalities=6, dropout=0.1):
        super().__init__()
        self.modality_embeddings = nn.Parameter(torch.randn(num_modalities, d_model) * 0.02)
        self.dropout = nn.Dropout(p=dropout)
    def forward(self, x, modality_idx):
        emb = self.modality_embeddings[modality_idx]
        return self.dropout(x + (emb.unsqueeze(0) if x.dim() == 2 else emb.unsqueeze(0).unsqueeze(0)))

class CustomTransformerEncoderLayer(nn.Module):
    def __init__(self, d_model, nhead, dim_feedforward=1024, dropout=0.1):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.norm1, self.dropout1 = nn.LayerNorm(d_model), nn.Dropout(dropout)
        self.linear1, self.linear2 = nn.Linear(d_model, dim_feedforward), nn.Linear(dim_feedforward, d_model)
        self.norm2, self.dropout2, self.dropout = nn.LayerNorm(d_model), nn.Dropout(dropout), nn.Dropout(dropout)
    def forward(self, src):
        src2, attn = self.self_attn(src, src, src)
        src = self.norm1(src + self.dropout1(src2))
        src = self.norm2(src + self.dropout2(self.linear2(self.dropout(F.relu(self.linear1(src))))))
        return src, attn

class CustomTransformerEncoder(nn.Module):
    def __init__(self, d_model, nhead, num_layers, dim_feedforward, dropout):
        super().__init__()
        self.layers = nn.ModuleList([CustomTransformerEncoderLayer(d_model, nhead, dim_feedforward, dropout) for _ in range(num_layers)])
        self.norm = nn.LayerNorm(d_model)
    def forward(self, src):
        weights, out = [], src
        for layer in self.layers:
            out, w = layer(out); weights.append(w)
        return self.norm(out), weights

class CustomTemporalTransformer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(len(config.STROKE_FEATURES), config.CUSTOM_TRANSFORMER_D_MODEL // 2), nn.ReLU(), nn.Dropout(config.DROPOUT),
            nn.LayerNorm(config.CUSTOM_TRANSFORMER_D_MODEL // 2), nn.Linear(config.CUSTOM_TRANSFORMER_D_MODEL // 2, config.CUSTOM_TRANSFORMER_D_MODEL),
            nn.ReLU(), nn.Dropout(config.DROPOUT), nn.LayerNorm(config.CUSTOM_TRANSFORMER_D_MODEL)
        )
        self.positional_encoding = LearnedPositionalEncoding(config.CUSTOM_TRANSFORMER_D_MODEL, config.MAX_LEN, config.PE_DROPOUT)
        self.transformer = CustomTransformerEncoder(
            config.CUSTOM_TRANSFORMER_D_MODEL, config.CUSTOM_TRANSFORMER_NUM_HEADS, config.CUSTOM_TRANSFORMER_NUM_LAYERS,
            config.CUSTOM_TRANSFORMER_FF_DIM, config.DROPOUT
        )
        self.output_proj = nn.Sequential(
            nn.Linear(config.CUSTOM_TRANSFORMER_D_MODEL, config.D_MODEL), nn.ReLU(), nn.Dropout(config.DROPOUT), nn.LayerNorm(config.D_MODEL)
        )
    def forward(self, x):
        x = self.positional_encoding(self.input_proj(x)).transpose(0, 1)
        x, w = self.transformer(x)
        return self.output_proj(x.mean(dim=1)), w

class OptimizedInferenceMultimodalCharacterRecognizer(nn.Module):
    def __init__(self, config, vocab_size):
        super().__init__()
        self.device = config.DEVICE
        self.normalize = transforms.Compose([transforms.Normalize(mean=[0.5]*3, std=[0.5]*3)])
        
        self.img_positional_encoding = SinusoidalPositionalEncoding2D(3, config.IMG_SIZE, config.IMG_SIZE, config.PE_DROPOUT)
        self.modality_type_embedding = ModalityTypeEmbedding(config.D_MODEL, 6, config.PE_DROPOUT)
        self.custom_temporal_transformer = CustomTemporalTransformer(config).to(self.device)
        self.spatial_encoder = SEEnhancedCNN(config).to(self.device)

        self.feature_processors = nn.ModuleDict({
            'hog': nn.Sequential(nn.Linear(config.EXPECTED_HOG_SIZE, 512), nn.ReLU(), nn.Dropout(config.DROPOUT), nn.LayerNorm(512), nn.Linear(512, config.D_MODEL)),
            'zoning': nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Dropout(config.DROPOUT), nn.LayerNorm(128), nn.Linear(128, config.D_MODEL)),
            'moments': nn.Sequential(nn.Linear(6, config.D_MODEL), nn.ReLU(), nn.Dropout(config.DROPOUT), nn.LayerNorm(config.D_MODEL)),
            'aggregate': nn.Sequential(nn.Linear(len(config.AGGREGATE_FEATURES), 128), nn.ReLU(), nn.Dropout(config.DROPOUT), nn.LayerNorm(128), nn.Linear(128, config.D_MODEL))
        }).to(self.device)

        self.cross_attention = nn.MultiheadAttention(config.D_MODEL, config.NUM_HEADS, dropout=config.DROPOUT, batch_first=True).to(self.device)
        self.cross_attn_ln = nn.LayerNorm(config.D_MODEL).to(self.device)

        self.classifier = nn.Sequential(
            nn.LayerNorm(config.D_MODEL), nn.Dropout(config.DROPOUT), nn.Linear(config.D_MODEL, 512), nn.ReLU(),
            nn.Dropout(config.DROPOUT), nn.LayerNorm(512), nn.Linear(512, vocab_size)
        ).to(self.device)

    def forward(self, batch):
        images = self.img_positional_encoding(self.normalize(batch['image'].to(self.device)))
        temporal_embed, _ = self.custom_temporal_transformer(batch['temporal'].to(self.device).permute(2, 0, 1))
        spatial_embed = self.spatial_encoder(images)

        def process_feat(name, key):
            x = batch[key].to(self.device)
            return self.feature_processors[name]((x - x.mean()) / (x.std() + 1e-6))

        hog_embed, zoning_embed = process_feat('hog', 'spatial_hog'), process_feat('zoning', 'spatial_zoning')
        moments_embed, aggregate_embed = process_feat('moments', 'spatial_moments'), process_feat('aggregate', 'aggregate')

        temporal_embed = self.modality_type_embedding(temporal_embed, 0); spatial_embed = self.modality_type_embedding(spatial_embed, 1)
        hog_embed = self.modality_type_embedding(hog_embed, 2); zoning_embed = self.modality_type_embedding(zoning_embed, 3)
        moments_embed = self.modality_type_embedding(moments_embed, 4); aggregate_embed = self.modality_type_embedding(aggregate_embed, 5)

        query = spatial_embed.unsqueeze(1)
        context = torch.stack([temporal_embed, hog_embed, zoning_embed, moments_embed, aggregate_embed], dim=1)
        fused, _ = self.cross_attention(query=query, key=context, value=context)
        
        return self.classifier(self.cross_attn_ln(fused + query).squeeze(1))
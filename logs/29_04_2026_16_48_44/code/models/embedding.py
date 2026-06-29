import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

class Encoder_TemporalEmbedding(nn.Module):
    def __init__(self, d_model, seq_len):
        super(Encoder_TemporalEmbedding, self).__init__()
        self.position_embedding = nn.Parameter(torch.zeros(1, seq_len, d_model))

    def forward(self, x):
        B, T = x.shape[:2]
        if T != self.position_embedding.size(1):
            position_embedding = self.position_embedding.transpose(1, 2)
            new_position_embedding = F.interpolate(
                position_embedding, size=(T), mode="nearest"
            )
            new_position_embedding = new_position_embedding.transpose(1, 2)
            x = x + new_position_embedding
        else:
            x = x + self.position_embedding
        return x
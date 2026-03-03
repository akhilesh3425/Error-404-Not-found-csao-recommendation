import torch
import torch.nn as nn
import torch.optim as optim

class CartEncoder(nn.Module):
    def __init__(self, embed_dim=128, num_heads=4, num_layers=2):
        super().__init__()
        self.embed_proj = nn.Linear(384, embed_dim)
        self.pos_encoding = nn.Parameter(torch.randn(10, embed_dim))
        encoder_layer = nn.TransformerEncoderLayer(d_model=embed_dim, nhead=num_heads, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.fc_out = nn.Linear(embed_dim, embed_dim)

    def forward(self, item_embeds):
        x = self.embed_proj(item_embeds) + self.pos_encoding[:item_embeds.size(1), :]
        x = self.transformer(x)
        cart_repr = x.mean(dim=1)
        return self.fc_out(cart_repr)

class RankingModel(nn.Module):
    def __init__(self, num_users, user_embed_dim=64, context_dim=32):
        super().__init__()
        self.cart_encoder = CartEncoder()
        self.user_embed = nn.Embedding(num_users+1, user_embed_dim)
        self.context_proj = nn.Linear(10, context_dim)
        self.combine = nn.Linear(128+user_embed_dim+context_dim, 128)
        self.scorer = nn.Linear(128, 1)

    def forward(self, cart_items, user_id, context, candidate_embeds, item_embed_matrix):
        # cart_items: (batch, seq_len) indices
        cart_embeds = item_embed_matrix[cart_items]  # (batch, seq_len, 384)
        cart_repr = self.cart_encoder(cart_embeds)
        user_vec = self.user_embed(user_id)
        context_vec = self.context_proj(context)
        combined = torch.cat([cart_repr, user_vec, context_vec], dim=-1)
        combined = torch.relu(self.combine(combined))
        # Score each candidate: dot product between combined and candidate embeddings
        scores = torch.matmul(combined.unsqueeze(1), candidate_embeds.permute(0,2,1))  # (batch, num_cand)
        scores = self.scorer(scores.unsqueeze(-1)).squeeze(-1)
        return torch.sigmoid(scores)

# Example training loop (simplified)
def train_step(model, optimizer, batch):
    # batch contains cart_items, user_id, context, candidate_embeds, labels
    optimizer.zero_grad()
    scores = model(batch.cart_items, batch.user_id, batch.context, batch.candidate_embeds, item_embed_matrix)
    loss = nn.BCELoss()(scores, batch.labels)
    loss.backward()
    optimizer.step()
    return loss.item()
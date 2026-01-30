"""
GAN-AraEmo: Generative Data Augmentation for Low-Resource Arabic Speech Emotion Recognition
Author: F. Jaskani
Framework: PyTorch 2.x
"""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
from torch.utils.data import Dataset, DataLoader
from torch.optim import Adam
import numpy as np
import random
from tqdm import tqdm

# ============================================================
# Configuration
# ============================================================
class Config:
    sample_rate = 16000
    n_mels = 80
    hop_length = 256
    win_length = 1024
    latent_dim = 128
    n_emotions = 8
    n_dialects = 6
    lr_G = 2e-4
    lr_D = 1e-4
    batch_size = 32
    epochs = 500
    lambda_rec = 10.0
    lambda_emo = 5.0
    lambda_per = 1.0
    device = "cuda" if torch.cuda.is_available() else "cpu"

cfg = Config()

# ============================================================
# Dataset Loader (using mel-spectrograms)
# ============================================================
class ArabicEmotionDataset(Dataset):
    def __init__(self, file_paths, labels, dialects):
        self.file_paths = file_paths
        self.labels = labels
        self.dialects = dialects
        self.mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=cfg.sample_rate,
            n_fft=cfg.win_length,
            hop_length=cfg.hop_length,
            n_mels=cfg.n_mels
        )

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        wav, sr = torchaudio.load(self.file_paths[idx])
        if sr != cfg.sample_rate:
            wav = torchaudio.functional.resample(wav, sr, cfg.sample_rate)
        mel = self.mel(wav).squeeze(0)
        mel = (mel - mel.mean()) / (mel.std() + 1e-6)
        return mel, self.labels[idx], self.dialects[idx]


# ============================================================
# Multi-Scale Attention Block
# ============================================================
class AttentionBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.q = nn.Conv2d(channels, channels // 8, 1)
        self.k = nn.Conv2d(channels, channels // 8, 1)
        self.v = nn.Conv2d(channels, channels, 1)
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        b, c, h, w = x.size()
        q = self.q(x).view(b, -1, h * w)
        k = self.k(x).view(b, -1, h * w)
        v = self.v(x).view(b, -1, h * w)
        attn = torch.bmm(q.permute(0, 2, 1), k)
        attn = F.softmax(attn, dim=-1)
        out = torch.bmm(v, attn.permute(0, 2, 1))
        out = out.view(b, c, h, w)
        return self.gamma * out + x


# ============================================================
# Generator: Multi-Scale with Attention
# ============================================================
class Generator(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(cfg.latent_dim + cfg.n_emotions + cfg.n_dialects, 512 * 4 * 4)

        def up_block(in_c, out_c):
            return nn.Sequential(
                nn.ConvTranspose2d(in_c, out_c, 4, 2, 1),
                nn.BatchNorm2d(out_c),
                nn.ReLU(True),
            )

        self.net = nn.Sequential(
            up_block(512, 256),
            AttentionBlock(256),
            up_block(256, 128),
            AttentionBlock(128),
            up_block(128, 64),
            AttentionBlock(64),
            nn.Conv2d(64, 1, 3, 1, 1),
            nn.Tanh()
        )

    def forward(self, z, emo, dia):
        x = torch.cat([z, emo, dia], dim=1)
        x = self.fc(x)
        x = x.view(x.size(0), 512, 4, 4)
        return self.net(x)


# ============================================================
# Discriminator: Spectral Norm + Dual Head
# ============================================================
def sn_conv(in_c, out_c, k, s, p):
    return nn.utils.spectral_norm(nn.Conv2d(in_c, out_c, k, s, p))

class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            sn_conv(1, 64, 4, 2, 1), nn.LeakyReLU(0.2, inplace=True),
            sn_conv(64, 128, 4, 2, 1), nn.LeakyReLU(0.2, inplace=True),
            sn_conv(128, 256, 4, 2, 1), nn.LeakyReLU(0.2, inplace=True),
            AttentionBlock(256),
        )
        self.auth_head = nn.Conv2d(256, 1, 4)
        self.emo_head = nn.Conv2d(256, cfg.n_emotions, 4)

    def forward(self, x):
        feat = self.features(x)
        auth = torch.sigmoid(self.auth_head(feat).view(x.size(0), -1))
        emo = self.emo_head(feat).view(x.size(0), cfg.n_emotions)
        return auth, emo


# ============================================================
# Emotion Classifier (Pre-Trained / Proxy)
# ============================================================
class EmotionClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            nn.Conv2d(1, 32, 3, 2, 1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, 2, 1), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(64, cfg.n_emotions)
        )

    def forward(self, x):
        return self.model(x)


# ============================================================
# Emotional Consistency Loss
# ============================================================
def emotional_consistency_loss(fake_mels, target_emotions, classifier):
    logits = classifier(fake_mels)
    return F.cross_entropy(logits, target_emotions)


# ============================================================
# Training Utilities
# ============================================================
def weights_init(m):
    if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear)):
        nn.init.normal_(m.weight, 0.0, 0.02)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)

# ============================================================
# Training Loop
# ============================================================
def train_gan(train_loader):
    G = Generator().to(cfg.device)
    D = Discriminator().to(cfg.device)
    Cemo = EmotionClassifier().to(cfg.device)

    G.apply(weights_init)
    D.apply(weights_init)
    Cemo.apply(weights_init)

    opt_G = Adam(G.parameters(), lr=cfg.lr_G, betas=(0.5, 0.999))
    opt_D = Adam(D.parameters(), lr=cfg.lr_D, betas=(0.5, 0.999))

    for epoch in range(cfg.epochs):
        G.train()
        D.train()
        g_loss_epoch, d_loss_epoch = 0.0, 0.0

        for real_mels, emo_labels, dia_labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{cfg.epochs}"):
            real_mels = real_mels.unsqueeze(1).to(cfg.device)
            emo_labels = F.one_hot(emo_labels, cfg.n_emotions).float().to(cfg.device)
            dia_labels = F.one_hot(dia_labels, cfg.n_dialects).float().to(cfg.device)

            # Train Discriminator
            z = torch.randn(real_mels.size(0), cfg.latent_dim).to(cfg.device)
            fake_mels = G(z, emo_labels, dia_labels).detach()
            auth_real, _ = D(real_mels)
            auth_fake, _ = D(fake_mels)
            d_loss = -torch.mean(torch.log(auth_real + 1e-8) + torch.log(1 - auth_fake + 1e-8))
            opt_D.zero_grad()
            d_loss.backward()
            opt_D.step()

            # Train Generator
            z = torch.randn(real_mels.size(0), cfg.latent_dim).to(cfg.device)
            fake_mels = G(z, emo_labels, dia_labels)
            auth_fake, emo_pred = D(fake_mels)
            adv_loss = -torch.mean(torch.log(auth_fake + 1e-8))
            emo_loss = F.cross_entropy(emo_pred, emo_labels.argmax(1))
            emo_consistency = emotional_consistency_loss(fake_mels, emo_labels.argmax(1), Cemo)
            g_loss = adv_loss + cfg.lambda_emo * emo_consistency + cfg.lambda_per * emo_loss
            opt_G.zero_grad()
            g_loss.backward()
            opt_G.step()

            g_loss_epoch += g_loss.item()
            d_loss_epoch += d_loss.item()

        print(f"Epoch {epoch+1}: G_loss={g_loss_epoch/len(train_loader):.4f}, D_loss={d_loss_epoch/len(train_loader):.4f}")

        if (epoch + 1) % 50 == 0:
            torch.save(G.state_dict(), f"checkpoints/G_epoch{epoch+1}.pt")
            torch.save(D.state_dict(), f"checkpoints/D_epoch{epoch+1}.pt")

    return G, D


# ============================================================
# Example Run (requires file lists)
# ============================================================
if __name__ == "__main__":
    os.makedirs("checkpoints", exist_ok=True)

    # Dummy paths for demonstration
    dummy_files = ["sample1.wav", "sample2.wav"]
    dummy_labels = torch.tensor([0, 1])
    dummy_dialects = torch.tensor([0, 1])
    dataset = ArabicEmotionDataset(dummy_files, dummy_labels, dummy_dialects)
    loader = DataLoader(dataset, batch_size=cfg.batch_size, shuffle=True)

    print("Starting training...")
    G, D = train_gan(loader)
    print("Training complete.")

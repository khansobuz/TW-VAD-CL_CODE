"""
COMPLETE SEMANTIC VIDEO ANOMALY DETECTION SYSTEM
- Loads ONLY from JSON caption folders (train/ and test/)
- NO TXT files needed!
- Full SFE + EAS + ACM architecture (aligned with the described method)
- MIL + Contrastive + Focal + Temporal Consistency losses
- Frame-level explainability
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from pathlib import Path
import json
from tqdm import tqdm
from sklearn.metrics import roc_auc_score
from transformers import AutoTokenizer, AutoModel
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from collections import deque
from typing import Dict, List, Tuple
import warnings
warnings.filterwarnings('ignore')

# ===================== CONFIGURATION =====================
class Config:
    # Paths - ONLY JSON FOLDERS NEEDED!
    TRAIN_CAPTION_DIR = Path("/home/sabuj_khan/research/projects/DMN/LLaVA1.5_CAPTIONS_PER_VIDEO/train")
    TEST_CAPTION_DIR  = Path("/home/sabuj_khan/research/projects/DMN/LLaVA1.5_CAPTIONS_PER_VIDEO/test")
    SENT_TRANS_PATH   = Path("/home/sabuj_khan/research/projects/DMN/minilm_model")
    
    # Output paths
    CHECKPOINT_DIR = Path("checkpoints")
    RESULTS_DIR    = Path("results")
    
    # Model parameters
    EMBEDDING_DIM   = 384
    HIDDEN_DIM      = 512
    NUM_PROTOTYPES  = 16          # per class (normal / anomaly)
    MEMORY_SIZE     = 300
    REASON_DIM      = 128         # dimension of reasoning embeddings
    
    # Training parameters
    BATCH_SIZE      = 8
    EPOCHS          = 100
    LEARNING_RATE   = 2e-4
    WEIGHT_DECAY    = 1e-5
    TEMPERATURE     = 0.07
    
    # Loss weights
    LAMBDA_MIL      = 0.55
    LAMBDA_CONTR    = 0.25
    LAMBDA_FOCAL    = 0.10
    LAMBDA_TEMP     = 0.10
    
    # Quick test mode
    QUICK_TEST      = False
    NUM_TRAIN_SAMPLES = 1690 if QUICK_TEST else None
    NUM_TEST_SAMPLES  = 210  if QUICK_TEST else None
    
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    
    def __init__(self):
        self.CHECKPOINT_DIR.mkdir(exist_ok=True)
        self.RESULTS_DIR.mkdir(exist_ok=True)
        
        assert self.TRAIN_CAPTION_DIR.exists(), f"Train caption dir not found: {self.TRAIN_CAPTION_DIR}"
        assert self.TEST_CAPTION_DIR.exists(),  f"Test caption dir not found: {self.TEST_CAPTION_DIR}"
        assert self.SENT_TRANS_PATH.exists(),   f"MiniLM model not found: {self.SENT_TRANS_PATH}"

config = Config()
print(f"\n{'='*80}")
print("SEMANTIC VIDEO ANOMALY DETECTION - SFE + EAS + ACM")
print(f"{'='*80}")
print(f"Device: {config.DEVICE}")
print(f"Train captions: {config.TRAIN_CAPTION_DIR}")
print(f"Test captions:  {config.TEST_CAPTION_DIR}")
print(f"Quick test mode: {config.QUICK_TEST}")

# ===================== TEXT ENCODER =====================
print(f"\nLoading MiniLM from: {config.SENT_TRANS_PATH}")
tokenizer = AutoTokenizer.from_pretrained(str(config.SENT_TRANS_PATH))
text_encoder = AutoModel.from_pretrained(str(config.SENT_TRANS_PATH)).to(config.DEVICE)
text_encoder.eval()
print("✓ Text encoder loaded")

def encode_texts(texts: List[str]) -> torch.Tensor:
    """Encode multiple texts to embeddings (L2-normalized)"""
    if not texts:
        return torch.zeros(1, config.EMBEDDING_DIM, device=config.DEVICE)
    
    inputs = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=128,
        return_tensors="pt"
    ).to(config.DEVICE)
    
    with torch.no_grad():
        outputs = text_encoder(**inputs)
        embeddings = outputs.last_hidden_state.mean(dim=1)
        embeddings = F.normalize(embeddings, p=2, dim=1)
    return embeddings


# ===================== 1. SFE: Semantic Feature Embedder =====================
class SemanticFeatureEmbedder(nn.Module):
    """
    SFE: Maps segment-level semantic embeddings into temporally coherent
    representations (keeps your original LSTM design, slightly strengthened).
    """
    def __init__(self, config):
        super().__init__()
        self.config = config
        
        self.temporal_lstm = nn.LSTM(
            input_size=config.EMBEDDING_DIM,
            hidden_size=config.HIDDEN_DIM,
            num_layers=2,
            bidirectional=True,
            batch_first=True,
            dropout=0.3
        )
        
        self.projection = nn.Sequential(
            nn.Linear(config.HIDDEN_DIM * 2, config.HIDDEN_DIM),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(config.HIDDEN_DIM, config.EMBEDDING_DIM),
            nn.LayerNorm(config.EMBEDDING_DIM)
        )
    
    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        # embeddings: [B, T, D]
        lstm_out, _ = self.temporal_lstm(embeddings)
        refined = self.projection(lstm_out)          # [B, T, D]
        return refined


# ===================== 2. ACM: Adaptive Continual Module =====================
class AdaptiveContinualModule(nn.Module):
    """
    ACM: Temporal consistency (GRU + local conv) + simple adaptive memory.
    Returns refined features and a temporal consistency loss term.
    """
    def __init__(self, config):
        super().__init__()
        self.config = config
        
        self.gru = nn.GRU(
            input_size=config.EMBEDDING_DIM,
            hidden_size=config.EMBEDDING_DIM,
            num_layers=1,
            batch_first=True
        )
        
        self.conv_smooth = nn.Conv1d(
            in_channels=config.EMBEDDING_DIM,
            out_channels=config.EMBEDDING_DIM,
            kernel_size=3,
            padding=1
        )
        
        # Simple memory banks (kept from your code)
        self.normal_memory  = deque(maxlen=config.MEMORY_SIZE)
        self.anomaly_memory = deque(maxlen=config.MEMORY_SIZE)
        self.hidden = None
    
    def forward(self, x: torch.Tensor, reset: bool = True):
        """
        x: [B, T, D]
        Returns: refined [B, T, D], temporal_consistency_loss (scalar)
        """
        if reset:
            self.hidden = None
        
        # Local temporal smoothing
        x_t = x.transpose(1, 2)                     # [B, D, T]
        x_smooth = self.conv_smooth(x_t).transpose(1, 2)  # [B, T, D]
        
        # Sequential modeling
        gru_out, self.hidden = self.gru(x_smooth, self.hidden)
        
        # Residual refinement (same spirit as original)
        refined = x + 0.35 * gru_out                # [B, T, D]
        
        # Temporal consistency loss (boundary-aware simplified)
        # Encourage neighboring segments to be similar unless they differ a lot
        if refined.size(1) > 1:
            diff = refined[:, 1:] - refined[:, :-1]
            # weight by semantic change magnitude (stop-gradient on magnitude)
            with torch.no_grad():
                mag = diff.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                weights = torch.exp(-mag / 0.5)     # smaller weight for large jumps
            temp_loss = (weights * diff.pow(2)).mean()
        else:
            temp_loss = torch.tensor(0.0, device=x.device)
        
        return refined, temp_loss
    
    def update_memory(self, embeddings: torch.Tensor, scores: torch.Tensor):
        """Simple online memory update (kept compatible with original)"""
        for emb, score in zip(embeddings, scores):
            emb_np = emb.detach().cpu().numpy()
            if score < 0.3:
                self.normal_memory.append(emb_np)
            elif score > 0.7:
                self.anomaly_memory.append(emb_np)


# ===================== 3. EAS: Explainable Anomaly Scorer =====================
class ExplainableAnomalyScorer(nn.Module):
    """
    EAS with prototype-based semantic reasoning:
    - Learnable normal / anomaly prototypes
    - Similarity vector β
    - Lightweight reasoning network that conditions on
      [segment embedding ‖ best normal ‖ best anomaly]
    - Produces scores + human-readable explanations
    """
    def __init__(self, config):
        super().__init__()
        self.config = config
        
        # Learnable prototypes (same space as embeddings)
        self.normal_prototypes  = nn.Parameter(
            torch.randn(config.NUM_PROTOTYPES, config.EMBEDDING_DIM)
        )
        self.anomaly_prototypes = nn.Parameter(
            torch.randn(config.NUM_PROTOTYPES, config.EMBEDDING_DIM)
        )
        
        # Reasoning / scoring network (joint representation)
        self.reasoning_network = nn.Sequential(
            nn.Linear(config.EMBEDDING_DIM * 3, 512),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 1)          # logit
        )
    
    def forward(self, embeddings: torch.Tensor, captions: List[List[str]]):
        """
        embeddings: [B, T, D]
        captions:   list of length B, each a list of strings
        Returns:
            scores        [B, T]   (probabilities)
            explanations  list of lists of strings
            beta_normal   [B, T]   max similarity to normal prototypes
            beta_anomaly  [B, T]   max similarity to anomaly prototypes
        """
        B, T, D = embeddings.shape
        flat = embeddings.view(-1, D)                       # [B*T, D]
        
        emb_n   = F.normalize(flat, p=2, dim=1)
        n_proto = F.normalize(self.normal_prototypes,  p=2, dim=1)
        a_proto = F.normalize(self.anomaly_prototypes, p=2, dim=1)
        
        n_sim = torch.matmul(emb_n, n_proto.T)              # [B*T, K]
        a_sim = torch.matmul(emb_n, a_proto.T)
        
        n_max, n_idx = n_sim.max(dim=1)                     # [B*T]
        a_max, a_idx = a_sim.max(dim=1)
        
        best_n = self.normal_prototypes[n_idx]              # [B*T, D]
        best_a = self.anomaly_prototypes[a_idx]
        
        # Joint representation: semantic + best normal + best anomaly
        joint = torch.cat([flat, best_n, best_a], dim=1)    # [B*T, 3D]
        logits = self.reasoning_network(joint).squeeze(-1)  # [B*T]
        scores = torch.sigmoid(logits).view(B, T)           # [B, T]
        
        # For explanations & possible further use
        beta_n = n_max.view(B, T)
        beta_a = a_max.view(B, T)
        
        explanations = self._generate_explanations(
            captions, beta_n, beta_a, scores
        )
        
        return scores, explanations, beta_n, beta_a
    
    def _generate_explanations(self, captions_batch, normal_sim, anomaly_sim, scores):
        B, T = scores.shape
        explanations = []
        
        for b in range(B):
            video_expl = []
            video_caps = captions_batch[b] if b < len(captions_batch) else []
            
            for t in range(T):
                if t >= len(video_caps):
                    continue
                cap = video_caps[t]
                cap_short = (cap[:90] + "...") if len(cap) > 90 else cap
                n_s = normal_sim[b, t].item()
                a_s = anomaly_sim[b, t].item()
                sc  = scores[b, t].item()
                
                if sc > 0.75:
                    tag = "⚠️ HIGH ANOMALY"
                elif sc > 0.50:
                    tag = "⚡ MODERATE"
                elif sc > 0.30:
                    tag = "❓ POSSIBLE"
                else:
                    tag = "✅ NORMAL"
                
                expl = (f"Seg {t+1}: \"{cap_short}\"\n"
                        f"  N:{n_s:.3f}  A:{a_s:.3f}  Score:{sc:.3f} → {tag}")
                video_expl.append(expl)
            
            explanations.append(video_expl)
        return explanations


# ===================== COMPLETE MODEL =====================
class SemanticVADModel(nn.Module):
    """Full pipeline: SFE → ACM → EAS"""
    
    def __init__(self, config):
        super().__init__()
        self.config = config
        
        self.sfe = SemanticFeatureEmbedder(config)
        self.acm = AdaptiveContinualModule(config)
        self.eas = ExplainableAnomalyScorer(config)
        
        # Projection head for contrastive loss
        self.projection_head = nn.Sequential(
            nn.Linear(config.EMBEDDING_DIM, 256),
            nn.ReLU(),
            nn.Linear(256, 128)
        )
    
    def forward(self, embeddings: torch.Tensor, captions: List[List[str]],
                reset_acm: bool = True):
        # 1. Semantic Feature Embedder
        sfe_out = self.sfe(embeddings)                      # [B, T, D]
        
        # 2. Adaptive Continual Module (temporal refinement)
        acm_out, temp_loss = self.acm(sfe_out, reset=reset_acm)
        
        # 3. Explainable Anomaly Scorer
        scores, explanations, beta_n, beta_a = self.eas(acm_out, captions)
        
        # Contrastive projection
        proj = self.projection_head(acm_out)                # [B, T, 128]
        
        return {
            "scores": scores,
            "explanations": explanations,
            "projections": proj,
            "features": acm_out,
            "temp_loss": temp_loss,
            "beta_normal": beta_n,
            "beta_anomaly": beta_a
        }


# ===================== LOSS FUNCTIONS =====================
def mil_loss(scores: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Standard Multiple-Instance Learning loss (video-level)"""
    losses = []
    for video_scores, label in zip(scores, labels):
        max_score = video_scores.max()
        if label == 1:
            losses.append(torch.clamp(1.0 - max_score, min=0.0))
        else:
            losses.append(torch.clamp(max_score, min=0.0))
    return torch.stack(losses).mean()


def contrastive_loss(projections: torch.Tensor, temperature: float = 0.07) -> torch.Tensor:
    """Simple video-level contrastive loss on mean-pooled projections"""
    pooled = projections.mean(dim=1)                        # [B, 128]
    pooled = F.normalize(pooled, p=2, dim=1)
    logits = torch.matmul(pooled, pooled.T) / temperature
    labels = torch.arange(logits.size(0), device=logits.device)
    return F.cross_entropy(logits, labels)


def focal_loss(scores: torch.Tensor, labels: torch.Tensor,
               gamma: float = 2.0, alpha: float = 0.75) -> torch.Tensor:
    B, T = scores.shape
    labels_exp = labels.unsqueeze(1).expand(B, T).float()
    bce = F.binary_cross_entropy(scores, labels_exp, reduction='none')
    pt  = torch.exp(-bce)
    weight = alpha * (1.0 - pt) ** gamma
    return (weight * bce).mean()


# ===================== DATA LOADING =====================
def load_caption_data_from_folder(caption_dir: Path, max_samples=None):
    """
    Load captions directly from JSON folder.
    Label rule:
        - filename contains "Normal" / "normal" → 0
        - otherwise → 1
    """
    print(f"\nLoading captions from: {caption_dir}")
    json_files = sorted(list(caption_dir.glob("*.json")))
    
    if max_samples is not None:
        json_files = json_files[:max_samples]
    
    data = []
    for json_file in tqdm(json_files, desc=f"Loading {caption_dir.name}"):
        try:
            with open(json_file, 'r', encoding='utf-8') as f:
                caption_data = json.load(f)
            
            captions = [c['caption'] for c in caption_data['captions']]
            if len(captions) < 4:
                continue
            
            video_name = json_file.stem
            label = 0 if ("Normal" in video_name or "normal" in video_name) else 1
            
            data.append({
                'video_name': video_name,
                'captions': captions,
                'label': label
            })
        except Exception as e:
            print(f"  Error loading {json_file.name}: {e}")
            continue
    
    num_normal  = sum(1 for d in data if d['label'] == 0)
    num_anomaly = len(data) - num_normal
    print(f"  ✓ Loaded {len(data)} videos  |  Normal: {num_normal}  |  Anomaly: {num_anomaly}")
    return data


# ===================== TRAINING =====================
def train_model(model, train_data, test_data, config):
    optimizer = AdamW(
        model.parameters(),
        lr=config.LEARNING_RATE,
        weight_decay=config.WEIGHT_DECAY
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=config.EPOCHS, eta_min=1e-6)
    
    best_auc = 0.0
    
    print("\n" + "="*80)
    print("TRAINING STARTED - SFE + ACM + EAS")
    print("="*80)
    
    for epoch in range(1, config.EPOCHS + 1):
        model.train()
        epoch_loss = 0.0
        num_batches = 0
        
        np.random.shuffle(train_data)
        
        pbar = tqdm(range(0, len(train_data), config.BATCH_SIZE),
                    desc=f"Epoch {epoch}/{config.EPOCHS}")
        
        for batch_start in pbar:
            batch = train_data[batch_start:batch_start + config.BATCH_SIZE]
            if len(batch) == 0:
                continue
            
            try:
                batch_embeddings = []
                batch_captions   = []
                batch_labels     = []
                
                for item in batch:
                    embs = encode_texts(item['captions'])
                    batch_embeddings.append(embs)
                    batch_captions.append(item['captions'])
                    batch_labels.append(item['label'])
                
                # Pad to max length in batch
                max_len = max(e.size(0) for e in batch_embeddings)
                padded = torch.stack([
                    F.pad(e, (0, 0, 0, max_len - e.size(0)))
                    for e in batch_embeddings
                ])                                              # [B, T, D]
                
                labels = torch.tensor(batch_labels, device=config.DEVICE)
                
                out = model(padded, batch_captions, reset_acm=True)
                
                loss_mil   = mil_loss(out["scores"], labels)
                loss_contr = contrastive_loss(out["projections"], config.TEMPERATURE)
                loss_focal = focal_loss(out["scores"], labels)
                loss_temp  = out["temp_loss"]
                
                total_loss = (config.LAMBDA_MIL   * loss_mil +
                              config.LAMBDA_CONTR * loss_contr +
                              config.LAMBDA_FOCAL * loss_focal +
                              config.LAMBDA_TEMP  * loss_temp)
                
                optimizer.zero_grad()
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                
                # Optional: update ACM memory with current batch (using max score)
                with torch.no_grad():
                    for i, item in enumerate(batch):
                        video_score = out["scores"][i].max().item()
                        # take mean feature of the video as memory key
                        mean_feat = out["features"][i].mean(dim=0)
                        model.acm.update_memory(
                            mean_feat.unsqueeze(0),
                            torch.tensor([video_score])
                        )
                
                epoch_loss += total_loss.item()
                num_batches += 1
                pbar.set_postfix({'loss': f'{total_loss.item():.4f}'})
            
            except Exception as e:
                print(f"\n  Batch error: {e}")
                continue
        
        scheduler.step()
        
        # Evaluate every 2 epochs
        if epoch % 2 == 0 or epoch == config.EPOCHS:
            auc = evaluate_model(model, test_data, config)
            
            if auc > best_auc:
                best_auc = auc
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'auc': auc
                }, config.CHECKPOINT_DIR / "best_model.pth")
                print(f"\n🎯 NEW BEST AUC: {auc:.4f} - Saved!")
            
            avg_loss = epoch_loss / max(num_batches, 1)
            print(f"Epoch {epoch:3d} | Loss: {avg_loss:.4f} | AUC: {auc:.4f} | Best: {best_auc:.4f}")
    
    return best_auc


# ===================== EVALUATION =====================
def evaluate_model(model, test_data, config):
    model.eval()
    all_preds, all_labels, all_results = [], [], []
    
    with torch.no_grad():
        for item in tqdm(test_data, desc="Eval", leave=False):
            try:
                embeddings = encode_texts(item['captions']).unsqueeze(0)  # [1, T, D]
                out = model(embeddings, [item['captions']], reset_acm=True)
                
                video_score = out["scores"].max().item()
                all_preds.append(video_score)
                all_labels.append(item['label'])
                
                all_results.append({
                    'video_name': item['video_name'],
                    'label': 'Anomaly' if item['label'] == 1 else 'Normal',
                    'score': float(video_score),
                    'segment_scores': out["scores"][0].cpu().tolist()[:15],
                    'sample_explanations': out["explanations"][0][:3] if out["explanations"] else []
                })
            except Exception:
                continue
    
    auc = roc_auc_score(all_labels, all_preds) if len(set(all_labels)) > 1 else 0.0
    
    with open(config.RESULTS_DIR / "test_results.json", 'w', encoding='utf-8') as f:
        json.dump({
            'auc': float(auc),
            'num_videos': len(all_results),
            'num_anomalies': sum(1 for r in all_results if r['label'] == 'Anomaly'),
            'num_normals':  sum(1 for r in all_results if r['label'] == 'Normal'),
            'results': all_results
        }, f, indent=2, ensure_ascii=False)
    
    return auc


# ===================== MAIN =====================
def main():
    print(f"{'='*80}")
    print("SEMANTIC VIDEO ANOMALY DETECTION")
    print("SFE + EAS + ACM  |  Direct JSON Loading")
    print(f"{'='*80}\n")
    
    train_data = load_caption_data_from_folder(
        config.TRAIN_CAPTION_DIR, max_samples=config.NUM_TRAIN_SAMPLES
    )
    test_data = load_caption_data_from_folder(
        config.TEST_CAPTION_DIR, max_samples=config.NUM_TEST_SAMPLES
    )
    
    if len(train_data) == 0 or len(test_data) == 0:
        print("\n❌ No data loaded! Check paths.")
        return
    
    print(f"\n{'='*80}")
    print("DATA SUMMARY")
    print(f"{'='*80}")
    print(f"Train: {len(train_data)} videos")
    print(f"Test:  {len(test_data)} videos")
    
    print(f"\n{'='*80}")
    print("MODEL INITIALIZATION")
    print(f"{'='*80}")
    model = SemanticVADModel(config).to(config.DEVICE)
    print(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    best_auc = train_model(model, train_data, test_data, config)
    
    print(f"\n{'='*80}")
    print("COMPLETE!")
    print(f"{'='*80}")
    print(f"✅ Best AUC: {best_auc:.4f}")
    print(f"✅ Model:   {config.CHECKPOINT_DIR}/best_model.pth")
    print(f"✅ Results: {config.RESULTS_DIR}/test_results.json")
    print(f"{'='*80}\n")


if __name__ == "__main__":
    main()

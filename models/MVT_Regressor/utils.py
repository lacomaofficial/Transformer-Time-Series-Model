# MVT/utils.py
import torch
import numpy as np
import pandas as pd
import os
from typing import List, Optional, Tuple
from schedulefree import AdamWScheduleFree
from tqdm import tqdm
from .configuration import MVT_Config
from .model import MVT_Regressor
from .features import download_data

def pinball_loss(y_true, y_pred, tau=0.5):
    err = y_true - y_pred
    return torch.mean(torch.where(err >= 0, tau * err, (tau - 1) * err))

def _train_core(
    ticker: str, 
    start_date: str, 
    save_dir: str, 
    config: YFTRegConfig, 
    pretrained_path: Optional[str] = None
) -> Tuple[float, Optional[str]]:
    """Internal core training logic. Returns (best_val_loss, saved_model_path)."""
    os.makedirs(save_dir, exist_ok=True)
    cfg = config
    
    print(f"\n{'='*60}\n Training model for {ticker}\n{'='*60}")
    
    # df = download_yf_data()
    feat_mean, feat_std = df.mean().values, df.std().values
    
    data_vals = df.values.astype(np.float32)
    seq_len = cfg.ctx + cfg.hor
    sequences = np.array([data_vals[i:i+seq_len] for i in range(len(data_vals) - seq_len + 1)])
    
    if len(sequences) < 20:
        print(f"⚠️ Skipping {ticker}: Insufficient data ({len(sequences)} samples)")
        return float('inf'), None

    split = int(len(sequences) * 0.8)
    tr_loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(torch.from_numpy(sequences[:split])), 
        batch_size=cfg.bs, shuffle=True, pin_memory=True, num_workers=2
    )
    val_loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(torch.from_numpy(sequences[split:])), 
        batch_size=cfg.bs, shuffle=False, pin_memory=True, num_workers=2
    )

    model = YFTRegModel(
        feature_dim=cfg.n_var,
        embed_dim=cfg.edim,
        num_heads=cfg.nh,
        num_layers=cfg.nl,
        horizon=cfg.hor,
        stochastic_depth_rate=getattr(cfg, 'stochastic_depth_rate', 0.0),
        dropout_attn=getattr(cfg, 'dropout_attn', 0.0),
        dropout_ffn=getattr(cfg, 'dropout_ffn', 0.0),
        enable_checkpointing=getattr(cfg, 'enable_checkpointing', False),
        patch_configs=getattr(cfg, 'patch_configs', [{"patch_size": 3, "lookback": cfg.ctx}]),
        min_seq_len=cfg.ctx
    ).to(cfg.dev)

    if pretrained_path and os.path.exists(pretrained_path):
        checkpoint = torch.load(pretrained_path, map_location=cfg.dev, weights_only=False)
        missing, unexpected = model.load_state_dict(checkpoint['model'], strict=False)
        print(f"✅ Loaded foundation weights from {os.path.basename(pretrained_path)}")
        if missing: print(f"   Missing keys: {len(missing)}")
        if unexpected: print(f"   Unexpected keys: {len(unexpected)}")
    
    optimizer = AdamWScheduleFree(model.parameters(), lr=cfg.lr, betas=(0.9, 0.95))
    taus = cfg.quantiles
    best_val, patience_cnt = float('inf'), 0
    
    for epoch in range(cfg.epochs):
        model.train(); optimizer.train(); t_loss = 0
        pbar = tqdm(tr_loader, desc=f"[{ticker}] E{epoch+1}/{cfg.epochs} Train", leave=False)
        for batch in pbar:
            full = batch[0].to(cfg.dev)
            inp, tgt = full[:, :cfg.ctx, :], full[:, cfg.ctx:, :]
            logits = model(inp)
            loss = sum(pinball_loss(tgt[:,:,0], logits[:,i,:], t) for i,t in enumerate(taus))
            optimizer.zero_grad(); loss.backward(); optimizer.step()
            t_loss += loss.item(); pbar.set_postfix({'loss': f'{loss.item():.4f}'})
            
        model.eval(); optimizer.eval(); v_loss = 0
        with torch.no_grad():
            for batch in tqdm(val_loader, desc=f"[{ticker}] Val", leave=False):
                full = batch[0].to(cfg.dev)
                inp, tgt = full[:, :cfg.ctx, :], full[:, cfg.ctx:, :]
                logits = model(inp)
                v_loss += sum(pinball_loss(tgt[:,:,0], logits[:,i,:], t) for i,t in enumerate(taus)).item()
                
        avg_v = v_loss / len(val_loader)
        
        if avg_v < best_val:
            best_val = avg_v; patience_cnt = 0
            torch.save({'model': model.state_dict(), 'mean': feat_mean, 'std': feat_std}, 
                      f"{save_dir}/yft_{ticker}.pth")
        else:
            patience_cnt += 1
            if patience_cnt >= cfg.pat: 
                print(f"✅ Early stopping for {ticker} at epoch {epoch+1}")
                break
                
    print(f"💾 Saved best model for {ticker} (Val Loss: {best_val:.4f})")
    return best_val, f"{save_dir}/yft_{ticker}.pth"

def train_ticker(ticker: str, start_date: str = "2023-01-01", 
                 save_dir: str = "yft_weights", config: Optional[YFTRegConfig] = None,
                 pretrained_path: Optional[str] = None):
    """Public wrapper for single ticker training."""
    cfg = config or YFTRegConfig()
    val_loss, path = _train_core(ticker, start_date, save_dir, cfg, pretrained_path)
    return val_loss != float('inf'), path

def forecast_ticker(ticker: str, weight_path: str, df_raw: pd.DataFrame, 
                    config: Optional[YFTRegConfig] = None):
    try:
        import plotly.graph_objects as go
    except ImportError:
        print("Plotly required for visualization: pip install plotly"); return

    checkpoint = torch.load(weight_path, map_location='cpu', weights_only=False)
    cfg = config or YFTRegConfig()
    
    model = YFTRegModel(
        feature_dim=cfg.n_var,
        embed_dim=cfg.edim,
        num_heads=cfg.nh,
        num_layers=cfg.nl,
        horizon=cfg.hor,
        stochastic_depth_rate=getattr(cfg, 'stochastic_depth_rate', 0.0),
        dropout_attn=getattr(cfg, 'dropout_attn', 0.0),
        dropout_ffn=getattr(cfg, 'dropout_ffn', 0.0),
        enable_checkpointing=getattr(cfg, 'enable_checkpointing', False),
        patch_configs=getattr(cfg, 'patch_configs', [{"patch_size": 3, "lookback": cfg.ctx}]),
        min_seq_len=cfg.ctx
    )
    
    model.load_state_dict(checkpoint['model'])
    model.eval()
    
    last_ctx = df_raw.values[-cfg.ctx:].astype(np.float32)
    with torch.no_grad():
        logits = model(torch.from_numpy(last_ctx).unsqueeze(0))
        
    m, s = checkpoint['mean'][0], checkpoint['std'][0]
    median_idx = cfg.quantiles.index(0.5) if 0.5 in cfg.quantiles else 4
    
    q10 = (logits[0,0,:].numpy() * s) + m
    q50 = (logits[0,median_idx,:].numpy() * s) + m
    q90 = (logits[0,8,:].numpy() * s) + m
    
    future_dates = pd.bdate_range(start=df_raw.index[-1] + pd.Timedelta(days=1), periods=cfg.hor)
    last_date, last_price = df_raw.index[-1], df_raw['Close'].iloc[-1]
    u_dates = pd.DatetimeIndex([last_date] + list(future_dates))
    u_med = np.concatenate([[last_price], q50])
    u_q10 = np.concatenate([[last_price], q10])
    u_q90 = np.concatenate([[last_price], q90])
    
    hist = df_raw[['Close']].tail(100).reset_index(); hist.columns = ['ds','y']
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hist["ds"], y=hist["y"], mode="lines", name="Historical Close", line=dict(color="#00FFFF", width=2)))
    fig.add_trace(go.Scatter(x=np.concatenate([u_dates, u_dates[::-1]]), y=np.concatenate([u_q90, u_q10[::-1]]), fill='toself', fillcolor='rgba(255,0,255,0.2)', line=dict(color='rgba(255,255,255,0)'), hoverinfo="skip", name="80% Confidence Interval"))
    fig.add_trace(go.Scatter(x=u_dates, y=u_med, mode="lines", name="YFT-Reg Forecast", line=dict(color="#FF00FF", width=3, dash="dash")))
    fig.update_layout(title=f"{ticker} Stock Price Forecast", template="plotly_dark", height=600)
    fig.show()

def run_batch_training(tickers: List[str], start_date: str = "2023-01-01", 
                       save_dir: str = "yft_weights", config: Optional[YFTRegConfig] = None,
                       use_transfer_learning: bool = True,
                       initial_pretrained_path: Optional[str] = None): # <--- ADDED THIS
    """Batch train multiple tickers sequentially, accepting weights from the previous ticker."""
    trained_tickers = []
    current_pretrained_path = initial_pretrained_path # <--- USES INITIAL PATH

    for ticker in tickers:
        try:
            success, saved_path = train_ticker(
                ticker, start_date=start_date, save_dir=save_dir, config=config,
                pretrained_path=current_pretrained_path if use_transfer_learning else None
            )
            if success: 
                trained_tickers.append(ticker)
                current_pretrained_path = saved_path
        except Exception as e:
            print(f"❌ Error training {ticker}: {e}")
            
    if trained_tickers:
        last_ticker = trained_tickers[-1]
        df_demo = download_yf_data(stock_ticker=last_ticker, start_date=start_date, apply_zscore=True)
        forecast_ticker(last_ticker, f"{save_dir}/yft_{last_ticker}.pth", df_demo, config=config)

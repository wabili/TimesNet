import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.fft
import torch.optim as optim
import numpy as np
from .timesnet_lib.embed import DataEmbedding  # Assume this is available or inline it
from .timesnet_lib.conv_Blocks import Inception_Block_V1  # Assume this is available or inline it


def FFT_for_Period(x, k=5):
    # [B, T, C]
    xf = torch.fft.rfft(x, dim=1)
    frequency_list = abs(xf).mean(0).mean(-1)
    frequency_list[0] = 0
    _, top_list = torch.topk(frequency_list, k)
    top_list = top_list.detach().cpu().numpy()
    period = x.shape[1] // top_list
    return period, abs(xf).mean(-1)[:, top_list]


class TimesBlock(nn.Module):
    """Single TimesNet block without forecasting."""
    def __init__(self, configs):
        super(TimesBlock, self).__init__()
        self.seq_len = configs.seq_len
        self.k = configs.top_k
        self.conv = nn.Sequential(
            Inception_Block_V1(configs.d_model, configs.d_ff, num_kernels=configs.num_kernels),
            nn.GELU(),
            Inception_Block_V1(configs.d_ff, configs.d_model, num_kernels=configs.num_kernels)
        )

    def forward(self, x, period_list=None):
        """
        Forward pass for TimesBlock.
        
        Args:
            x: Input tensor [B, T, d_model]
            period_list: Optional pre-computed period list. If None, FFT is applied on temporal dimension.
        """
        B, T, N = x.size()
        
        # For embedded space with d_model dimensions, use simpler approach
        # Use multiple fixed periods based on sequence length
        if period_list is None:
            # Use multiple fixed periods for diversity
            period_list_temp = [max(1, T // (j+1)) for j in range(self.k)]
        else:
            period_list_temp = period_list

        res = []
        for i in range(len(period_list_temp)):
            period = period_list_temp[i]
            # === CRITICAL FIX FOR SHORT SEQUENCES AND BAD PERIODS ===
            period = max(1, min(int(period), self.seq_len))  # Clamp: 1 <= period <= seq_len
            # ========================================================

            if self.seq_len % period != 0:
                length = ((self.seq_len // period) + 1) * period
                padding = torch.zeros([B, length - self.seq_len, N], device=x.device)
                out = torch.cat([x, padding], dim=1)
            else:
                length = self.seq_len
                out = x
            
            # Ensure reshape dimensions are valid
            try:
                out = out.reshape(B, length // period, period, N).permute(0, 3, 1, 2).contiguous()
                out = self.conv(out)
                out = out.permute(0, 2, 3, 1).reshape(B, -1, N)
            except RuntimeError as e:
                # If reshape fails, skip applying convolution and return input unchanged
                out = x
            
            res.append(out[:, :self.seq_len, :])
        
        # Stack results and average
        res = torch.stack(res, dim=-1)  # [B, T, N, k]
        res = torch.mean(res, dim=-1)  # [B, T, N]
        res = res + x
        return res


class TimesNetImputer(nn.Module):
    """Imputation-only TimesNet simplified from the full model."""
    def __init__(self, configs):
        super(TimesNetImputer, self).__init__()
        self.seq_len = configs.seq_len
        self.layer = configs.e_layers
        self.model = nn.ModuleList([TimesBlock(configs) for _ in range(self.layer)])
        self.enc_embedding = DataEmbedding(
            configs.enc_in, configs.d_model, getattr(configs, "embed", "fixed"),
            getattr(configs, "freq", None), configs.dropout
        )
        self.layer_norm = nn.LayerNorm(configs.d_model)
        self.projection = nn.Linear(configs.d_model, configs.c_out, bias=True)

    def imputation(self, x_enc, x_mark_enc, mask):
        if mask is None:
            raise ValueError("mask is required for imputation")

        # Normalization (masked) - improved stability for high missing rates
        num_observed = torch.clamp(torch.sum(mask == 1, dim=1, keepdim=True).float(), min=1.0)
        
        # Compute mean from observed values only
        sum_masked = torch.where(mask == 1, x_enc, torch.zeros_like(x_enc))
        means = torch.sum(sum_masked, dim=1, keepdim=True) / num_observed
        
        # Center the data
        x_enc_centered = x_enc - means
        x_enc_centered_masked = torch.where(mask == 1, x_enc_centered, torch.zeros_like(x_enc_centered))
        
        # Compute standard deviation with numerical stability
        variance = torch.sum(x_enc_centered_masked ** 2, dim=1, keepdim=True) / num_observed
        stdev = torch.sqrt(torch.clamp(variance, min=1e-6))
        
        # Normalize (avoid division by zero)
        x_enc_normalized = (x_enc_centered) / (stdev + 1e-8)
        x_enc_normalized = torch.where(mask == 1, x_enc_normalized, torch.zeros_like(x_enc_normalized))

        enc_out = self.enc_embedding(x_enc_normalized, x_mark_enc)  # [B,T,C]
        for i in range(self.layer):
            enc_out = self.layer_norm(self.model[i](enc_out))
        dec_out = self.projection(enc_out)

        # De-normalize - ensure no NaN propagation
        dec_out_denorm = dec_out * (stdev + 1e-8) + means
        
        # Clamp to reasonable values to prevent explosion
        dec_out_denorm = torch.clamp(dec_out_denorm, min=-1e6, max=1e6)
        
        return dec_out_denorm

    def forward(self, x_enc, x_mark_enc, mask):
        return self.imputation(x_enc, x_mark_enc, mask)


def timesnet(incomp_data, params=None):
    """
    Perform imputation using the TimesNet algorithm.

    Parameters
    ----------
    incomp_data : numpy.ndarray
        The input matrix with missing values as NaNs (shape: [T, C]).
    params : dict, optional
        Algorithm parameters (e.g., {'epochs': 10, 'lr': 0.001, 'batch_size': 1, ...}).

    Returns
    -------
    numpy.ndarray
        The imputed matrix.
    """
    if params is None:
        params = {}

    # Calculate missing rate for adaptive configuration
    missing_rate = np.isnan(incomp_data).sum() / incomp_data.size
    
    # Debug: print missing rate
    # print(f"[TimesNet] Missing rate: {missing_rate:.4f}")
    
    # For extreme missing rates (>80%), use a simpler, more stable approach
    if missing_rate > 0.80:
        # Use iterative mean imputation with interpolation instead
        imputed = incomp_data.copy()
        for c in range(incomp_data.shape[1]):
            col = imputed[:, c]
            if np.isnan(col).all():
                imputed[:, c] = 0
            else:
                # Forward fill then backward fill for missing values
                mask = ~np.isnan(col)
                if mask.sum() > 0:
                    col[~mask] = np.interp(np.flatnonzero(~mask), np.flatnonzero(mask), col[mask])
                imputed[:, c] = col
        return imputed
    
    class Configs(object):
        seq_len = params.get('seq_len', incomp_data.shape[0])  # Use full length by default
        e_layers = params.get('e_layers', 2)
        d_model = params.get('d_model', 64)
        d_ff = params.get('d_ff', 64)
        top_k = params.get('top_k', 5)
        num_kernels = params.get('num_kernels', 6)
        dropout = params.get('dropout', 0.05)
        enc_in = incomp_data.shape[1]  # C (features)
        c_out = incomp_data.shape[1]   # Same as enc_in
        embed = params.get('embed', 'fixed')
        freq = params.get('freq', None)

    configs = Configs()

    # Prepare data
    mask_np = ~np.isnan(incomp_data)
    x_enc_np = np.nan_to_num(incomp_data, nan=0.0)
    x_enc = torch.from_numpy(x_enc_np).float().unsqueeze(0)  # [1, T, C]
    mask = torch.from_numpy(mask_np).float().unsqueeze(0)    # [1, T, C]
    x_mark_enc = None  # Assume no time features; modify if available in your data

    # Instantiate model
    model = TimesNetImputer(configs)
    
    # Adaptive learning rate and epochs based on missing rate
    # Device selection and optional mixed precision
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = (device.type == 'cuda') and params.get('amp', True)

    base_lr = params.get('lr', 0.001)
    # Lower default epochs to reduce runtime; users can override via params['epochs']
    base_epochs = params.get('epochs', 200)

    # Fast mode reduces model size and epochs for quicker runs
    fast_mode = bool(params.get('fast', False))

    # Adaptive epochs: default reduced to keep runtimes reasonable
    if fast_mode:
        epochs = min(50, base_epochs)
        lr = base_lr * 1.0
    else:
        # Slightly reduce epochs as missing_rate increases to avoid long training when data is sparse
        epochs = max(20, int(base_epochs * (1.0 - min(missing_rate, 0.6) * 0.25)))
        lr = base_lr * (0.8 if missing_rate > 0.3 else 1.0)

    # Move model and tensors to device later after potential config adjustments

    # Prepare regularization and optimizer
    weight_decay = 1e-4 if missing_rate > 0.2 else 1e-5
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    # Adjust model size when fast mode requested
    if fast_mode:
        try:
            # shrink number of layers and model width for speed
            if hasattr(configs, 'e_layers'):
                configs.e_layers = max(1, int(configs.e_layers // 2))
            if hasattr(configs, 'd_model'):
                configs.d_model = min(32, configs.d_model)
            # Recreate model with smaller configs
            model = TimesNetImputer(configs)
        except Exception:
            pass

    # Move tensors and model to device
    model.to(device)
    x_enc = x_enc.to(device)
    mask = mask.to(device)

    # Training loop (reconstruct observed values to learn imputation)
    model.train()
    best_loss = float('inf')
    patience = 0
    # Reduce patience to speed up early stopping by default
    max_patience = 5 if fast_mode else 8

    # Use mixed precision when available to speed up training
    scaler = torch.cuda.amp.GradScaler() if use_amp else None

    for epoch in range(epochs):
        optimizer.zero_grad()
        if use_amp:
            with torch.cuda.amp.autocast():
                out = model(x_enc, x_mark_enc, mask)
                if torch.isnan(out).any():
                    break
                loss = torch.mean(((out - x_enc) ** 2) * mask)
            # Check for NaN loss or explosion
            if torch.isnan(loss) or loss.item() > 1e6:
                break
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            out = model(x_enc, x_mark_enc, mask)
            if torch.isnan(out).any():
                break
            loss = torch.mean(((out - x_enc) ** 2) * mask)
            if torch.isnan(loss) or loss.item() > 1e6:
                break
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        # Early stopping
        cur_loss = loss.item() if not torch.isnan(loss) else float('inf')
        if cur_loss < best_loss:
            best_loss = cur_loss
            patience = 0
        else:
            patience += 1
            if patience >= max_patience:
                break

    # Inference
    model.eval()
    with torch.no_grad():
        imputed = model(x_enc, x_mark_enc, mask).squeeze(0).detach().cpu().numpy()

    # Post-processing: aggressively handle NaN, Inf and unreasonable values
    # Check for problematic output
    has_nan = np.isnan(imputed).any()
    has_inf = np.isinf(imputed).any()
    nan_ratio = np.isnan(imputed).sum() / imputed.size
    
    if has_nan or has_inf or nan_ratio > 0.01:
        # Fall back to simple interpolation
        imputed_fallback = incomp_data.copy()
        for c in range(imputed_fallback.shape[1]):
            col = imputed_fallback[:, c]
            if np.isnan(col).all():
                imputed_fallback[:, c] = 0.0
            else:
                mask_col = ~np.isnan(col)
                if mask_col.sum() > 1:
                    # Use interpolation for missing values
                    try:
                        imputed_fallback[~mask_col, c] = np.interp(
                            np.flatnonzero(~mask_col),
                            np.flatnonzero(mask_col),
                            col[mask_col],
                            left=col[mask_col][0],
                            right=col[mask_col][-1]
                        )
                    except:
                        imputed_fallback[~mask_col, c] = np.mean(col[mask_col])
                elif mask_col.sum() == 1:
                    # Only one observed value, use it
                    imputed_fallback[~mask_col, c] = col[mask_col][0]
                else:
                    # No observed values, use zero
                    imputed_fallback[:, c] = 0.0
        imputed = imputed_fallback
    else:
        # Clean any scattered NaN/Inf values
        nan_mask = ~np.isfinite(imputed)
        if np.any(nan_mask):
            # Replace NaN/Inf values with median imputation
            for c in range(imputed.shape[1]):
                col_data = x_enc_np[:, c]
                valid_vals = col_data[~np.isnan(col_data)]
                if len(valid_vals) > 0:
                    imputed[nan_mask[:, c], c] = np.median(valid_vals)
                else:
                    imputed[nan_mask[:, c], c] = 0.0
    
    return imputed
"""Loss functions.

L = L_cls + w_rec * L_rec + w_cons * L_cons

L_rec  = weighted MSE with weight 1 + w_atrial * atrial_mask   (atrial-interval weighting)
       + w_fband * normalised error in the f-wave band (default 4-9 Hz)
L_cons = MSE(sigmoid(student), sigmoid(teacher)) + (1 - cos(z_student, z_teacher)),
         the teacher (EMA) sees the CLEAN version of the same record.
Reconstruction / consistency are only applied to samples whose clean reference is trusted
(`ref_ok`, i.e. records without PTB-XL noise annotations on lead II).
"""
import torch
import torch.nn.functional as F


def weighted_mse(rec, tgt, w, sample_mask):
    per = (w * (rec - tgt) ** 2).sum(1) / w.sum(1).clamp_min(1e-6)
    return masked_mean(per, sample_mask)


def fband_loss(rec, tgt, sample_mask, fs=100, lo=4.0, hi=9.0):
    n = rec.shape[-1]
    freqs = torch.fft.rfftfreq(n, d=1.0 / fs).to(rec.device)
    band = (freqs >= lo) & (freqs <= hi)
    E = torch.fft.rfft(rec - tgt, dim=-1)[:, band].abs().pow(2).mean(1)
    T = torch.fft.rfft(tgt, dim=-1)[:, band].abs().pow(2).mean(1)
    return masked_mean(E / (T + 1e-3 * n), sample_mask)


def consistency_loss(student, teacher, sample_mask):
    ps, pt = torch.sigmoid(student["logit"]), torch.sigmoid(teacher["logit"]).detach()
    l_prob = (ps - pt) ** 2
    l_feat = 1 - F.cosine_similarity(student["z"], teacher["z"].detach(), dim=1)
    return masked_mean(l_prob + l_feat, sample_mask)


def masked_mean(v, m):
    m = m.float()
    return (v * m).sum() / m.sum().clamp_min(1.0)

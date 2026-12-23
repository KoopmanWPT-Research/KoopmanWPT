"""Daily dynamics, two-offset Haar packets, a boundary correction and fleet adjustment.

Inputs are standardized histories of shape [batch, 5 * H, channels].
The reference model uses H = 144 or 288 and 20,207 trainable parameters.
"""

from typing import Tuple
import math
import torch
from torch import nn
import torch.nn.functional as F

PROBES = (
    "full",
    "no_dynamics",
    "hold_states",
    "no_empirical",
    "no_cosine",
    "no_packets",
    "no_packet_map",
    "no_packet_shrinkage",
    "offset_0",
    "offset_8",
)


def _maybe_jit(fn):
    try:
        return torch.jit.script(fn)
    except OSError:
        return fn


def _mlp(d_in: int, d_hid: int, d_out: int, init_std: float = 0.01, drop: float = 0.0):
    layers = [nn.Linear(d_in, d_hid), nn.SiLU()]
    if drop > 0.0:
        layers.append(nn.Dropout(drop))
    layers.append(nn.Linear(d_hid, d_out))
    net = nn.Sequential(*layers)
    nn.init.normal_(net[-1].weight, std=init_std)
    nn.init.zeros_(net[-1].bias)
    return net


def _zero_bias_mlp(
    d_in: int, d_hid: int, d_out: int, init_std: float = 0.02, drop: float = 0.0
):
    layers = [nn.Linear(d_in, d_hid, bias=False), nn.SiLU()]
    if drop > 0.0:
        layers.append(nn.Dropout(drop))
    layers.append(nn.Linear(d_hid, d_out, bias=False))
    net = nn.Sequential(*layers)
    nn.init.normal_(net[-1].weight, std=init_std)
    return net


def _chebyshev(w: torch.Tensor, deg: int = 6) -> torch.Tensor:
    u = 2.0 * w - 1.0
    cols = [torch.ones_like(u), u]
    for _ in range(2, deg):
        cols.append(2.0 * u * cols[-1] - cols[-2])
    return torch.stack(cols[:deg], dim=-1)


def _inv_sigmoid(y: float) -> float:
    y = min(max(y, 1e-4), 1.0 - 1e-4)
    return math.log(y / (1.0 - y))


def _lorentz_neg_limit(
    d: torch.Tensor, c_scale: torch.Tensor, g_prot: torch.Tensor
) -> torch.Tensor:
    return torch.where(
        d < 0.0, d / (1.0 + g_prot * ((-d).relu() / c_scale).square()), d
    )


def _build_trig_basis(h: int, k_b: int) -> torch.Tensor:
    t = torch.arange(h, dtype=torch.float32) / float(h)
    ks = torch.arange(1, k_b + 1, dtype=torch.float32).unsqueeze(1)
    ang = 2.0 * math.pi * ks * t.unsqueeze(0)
    sc = math.sqrt(2.0 / float(h))
    return torch.cat([sc * torch.cos(ang), sc * torch.sin(ang)], dim=0).contiguous()


def _build_dct5_basis(h: int, k_g: int) -> torch.Tensor:
    l5 = 5 * h
    u = (torch.arange(l5, dtype=torch.float32) + 0.5) / float(l5)
    ms = torch.arange(1, k_g + 1, dtype=torch.float32).unsqueeze(1)
    return (
        math.sqrt(2.0 / float(l5)) * torch.cos(math.pi * ms * u.unsqueeze(0))
    ).contiguous()


def _build_haar_wpt16_matrix() -> torch.Tensor:
    """Construct exact 16x16 orthonormal 4-level Haar wavelet packet matrix W16 (rows = packet basis)."""
    s = 0.7071067811865475
    y = torch.eye(16, dtype=torch.float32).unsqueeze(-2)  # [16, 1, 16]
    for _ in range(4):
        p = y.shape[-2]
        m = y.shape[-1] // 2
        y2 = y.reshape(16, p, m, 2)
        lo = (y2[..., 0] + y2[..., 1]) * s
        hi = (y2[..., 0] - y2[..., 1]) * s
        y = torch.stack([lo, hi], dim=-2).reshape(16, p * 2, m)
    return y.squeeze(-1).t().contiguous()  # [16, 16]


def _build_suffix_mat(h: int) -> torch.Tensor:
    mat = torch.zeros(h, 7, dtype=torch.float32)
    mat[-1, 0] = 1.0
    k30 = max(1, h // 48)
    mat[-k30:, 1] = 1.0 / float(k30)
    k1h = max(1, h // 24)
    mat[-k1h:, 2] = 1.0 / float(k1h)
    k3h = max(1, h // 8)
    mat[-k3h:, 3] = 1.0 / float(k3h)
    k6h = max(1, h // 4)
    mat[-k6h:, 4] = 1.0 / float(k6h)
    half = max(1, h // 2)
    mat[-half:, 5] = 0.5 / float(half)
    mat[-k6h:, 5] += 0.5 / float(k6h)
    mat[:, 6] = mat[:, 0] - mat[:, 2]
    return mat.contiguous()


def _build_m_cv() -> torch.Tensor:
    m = torch.zeros(5, 6, dtype=torch.float32)
    m[1, 0] = 1.0
    m[2, 0] = -1.0
    m[2, 1] = 1.0
    m[3, 1] = -1.0
    m[3, 2] = 1.0
    m[4, 2] = -1.0
    m[0:2, 3] = 0.5
    m[2, 3] = -1.0
    m[0:3, 4] = 1.0 / 3.0
    m[3, 4] = -1.0
    m[0:4, 5] = 0.25
    m[4, 5] = -1.0
    return m.contiguous()


@_maybe_jit
def _preproc_kwg(
    x: torch.Tensor,
    lin: torch.Tensor,
    time_grid: torch.Tensor,
    phi_trig: torch.Tensor,
    psi_dct5: torch.Tensor,
    w16_t: torch.Tensor,
    om_k: torch.Tensor,
    suf_mat: torch.Tensor,
    m_cv: torch.Tensor,
    h: int,
    k_b: int,
    use_koopman: bool,
    use_wpt: bool,
    use_bridge: bool,
    use_stein: bool,
) -> Tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    b = x.shape[0]
    c = x.shape[2]
    n = b * c
    a = x.transpose(1, 2).reshape(n, 5, h)
    var, mu = torch.var_mean(a, dim=(1, 2), correction=0, keepdim=True)
    sd = (var + 1e-5).sqrt()
    z = (a - mu) / sd
    mu0 = mu[:, 0]
    sd0 = sd[:, 0]
    zt = z.reshape(n, 5 * h)

    dc = z.mean(dim=-1)
    wave_naive = z - dc.unsqueeze(-1)

    half = h // 2
    ma_int = F.avg_pool1d(zt.unsqueeze(1), kernel_size=h, stride=1).squeeze(1)[
        :, : 4 * h
    ]
    r_int = zt[:, half : half + 4 * h] - ma_int
    tpl = torch.roll(r_int.reshape(n, 4, h), shifts=half, dims=2).mean(dim=1)
    w_mean = tpl - tpl.mean(dim=1, keepdim=True)
    u_aper = (z - w_mean.unsqueeze(1)).reshape(n, 5 * h)

    kw = max(2, h // 2)
    pl = kw // 2
    pr = kw - 1 - pl
    l_cont = (
        F.avg_pool1d(
            F.pad(u_aper.unsqueeze(1), (pl, pr), mode="replicate"),
            kernel_size=kw,
            stride=1,
        )
        .squeeze(1)
        .reshape(n, 5, h)
    )
    wave_gf = z - l_cont
    wave_gf = wave_gf - wave_gf.mean(dim=-1, keepdim=True)

    suf = u_aper[:, -h:] @ suf_mat
    u_1h = suf[:, 2:3]
    u_edge = suf[:, 5:6]

    impact = dc.square().mean(dim=1, keepdim=True)
    curve = w_mean.square().mean(dim=1, keepdim=True)
    snr = ((curve - 0.2) / 0.8).clamp(0.0, 1.0)
    trend_proj = (dc * lin).sum(dim=1, keepdim=True)
    r2_trend = (trend_proj.square() / (5.0 * impact + 1e-4)).clamp(0.0, 1.0)
    w_avg = wave_naive.mean(dim=1, keepdim=True)
    v_bet = (wave_naive - w_avg).square().mean(dim=(1, 2)).unsqueeze(1)
    level_last = dc[:, -1:]
    speed = (
        (wave_naive[:, -1] - w_avg.squeeze(1))
        .diff(dim=1)
        .square()
        .mean(dim=1, keepdim=True)
    )

    e_dc = (dc @ m_cv).square().view(n, 2, 3).sum(dim=2)
    delta_dc = (e_dc[:, 1:2] - e_dc[:, 0:1]) / (e_dc[:, 1:2] + e_dc[:, 0:1] + 1e-3)
    e_wv = (
        torch.matmul(m_cv.t(), wave_naive)
        .square()
        .view(n, 2, 3, h)
        .mean(dim=3)
        .sum(dim=2)
    )
    delta_wv = (e_wv[:, 1:2] - e_wv[:, 0:1]) / (e_wv[:, 1:2] + e_wv[:, 0:1] + 1e-3)

    z_mn = zt.amin(dim=1)
    z_mx = zt.amax(dim=1)
    z_min = (z_mn.unsqueeze(1) / 3.0).clamp(-3.0, 0.0)
    z_max = (z_mx.unsqueeze(1) / 3.0).clamp(0.0, 3.0)

    log_sd0 = sd0.log1p()
    log_vbet = v_bet.log1p()
    ctx_in = torch.cat(
        [
            log_sd0,
            dc,
            u_1h,
            u_edge,
            snr,
            log_vbet,
            impact,
            r2_trend,
            speed.log1p(),
            delta_dc,
            delta_wv,
            z_min,
            z_max,
            trend_proj,
        ],
        dim=1,
    )
    st_base = torch.cat(
        [
            impact,
            curve,
            snr,
            r2_trend,
            log_vbet,
            level_last,
            u_1h,
            log_sd0,
            delta_dc,
            delta_wv,
            z_min,
            z_max,
        ],
        dim=1,
    )

    d5_g = a[:, 4].mean(dim=1, keepdim=True)
    d12_g = a[:, 4, -half:].mean(dim=1, keepdim=True)
    sust = torch.where(
        (d5_g * d12_g) > 0.0,
        torch.minimum(d5_g.abs(), d12_g.abs()),
        torch.zeros_like(d5_g),
    )
    u_sust = ((sust - 4.5) / 2.0).clamp(0.0, 1.0)
    m_sust = u_sust * u_sust * (3.0 - 2.0 * u_sust)
    g_prot = (1.0 - r2_trend.square()) * (1.0 - m_sust)

    empty = torch.empty((0,), dtype=zt.dtype, device=zt.device)

    if use_koopman:
        c5 = torch.matmul(wave_gf, phi_trig.t())
        dct5 = torch.matmul(zt, psi_dct5.t())
        c_old = c5[:, :4].mean(dim=1)
        c_d5 = c5[:, 4]
        dc_re = c_d5[:, :k_b] - c_old[:, :k_b]
        dc_im = c_d5[:, k_b:] - c_old[:, k_b:]
        o_re = c_old[:, :k_b]
        o_im = c_old[:, k_b:]
        p_old = (o_re.square() + o_im.square()).sum(dim=1, keepdim=True)
        p_om = ((o_re.square() + o_im.square()) * om_k.square()).sum(
            dim=1, keepdim=True
        )
        d_amp = (
            (dc_re * o_re + dc_im * o_im).sum(dim=1, keepdim=True) / (p_old + 0.15)
        ).clamp(-0.65, 0.65)
        d_phi = (
            ((o_re * dc_im - o_im * dc_re) * om_k).sum(dim=1, keepdim=True)
            / (p_om + 0.15)
        ).clamp(-0.65, 0.65)
        w_amp_tpl = d_amp * wave_gf[:, :4].mean(dim=1)
        ph_coeff = torch.cat([-(d_phi * om_k) * o_im, (d_phi * om_k) * o_re], dim=1)
        w_ph_tpl = ph_coeff @ phi_trig
    else:
        c5 = empty
        dct5 = empty
        w_amp_tpl = empty
        w_ph_tpl = empty

    if use_wpt:
        s_len = h // 16
        w_both = torch.stack(
            [wave_gf, torch.roll(wave_gf, shifts=8, dims=-1)], dim=0
        )  # [2, n, 5, h]
        wpt_s = torch.matmul(w_both.view(2, n, 5, s_len, 16), w16_t)  # [2, n, 5, s, 16]
        wpt_mu = wpt_s.mean(dim=2)  # [2, n, s, 16]
        wpt_var = (wpt_s - wpt_mu.unsqueeze(2)).square().mean(dim=2)  # [2, n, s, 16]
        wpt_flat = wpt_s.permute(0, 1, 3, 2, 4).reshape(2 * n, s_len, 80)  # [2n, s, 80]
    else:
        wpt_mu = empty
        wpt_var = empty
        wpt_flat = empty

    if use_bridge:
        u2_raw = u_aper[:, -2 * h :]
        u_days = u_aper.reshape(n, 5, h)
        k1h = max(1, h // 24)
        k4h = max(1, h // 6)
        k12h = max(1, h // 2)
        u_s1 = u_days[:, :, -k1h:].mean(dim=2)
        v_p1 = u_days[:, :, :k1h].mean(dim=2)
        u_s4 = u_days[:, :, -k4h:].mean(dim=2)
        v_p4 = u_days[:, :, :k4h].mean(dim=2)
        u_s12 = u_days[:, :, -k12h:].mean(dim=2)
        v_p12 = u_days[:, :, :k12h].mean(dim=2)
        u_src = torch.stack([u_s1[:, :4], u_s4[:, :4], u_s12[:, :4]], dim=1)
        v_tgt = torch.stack([v_p1[:, 1:], v_p4[:, 1:], v_p12[:, 1:]], dim=1)
        beta_arx = (
            (u_src * v_tgt).sum(dim=2) / (u_src.square().sum(dim=2) + 0.50)
        ).clamp(-0.5, 1.2)
        arx_pred = beta_arx * torch.stack([u_s1[:, 4], u_s4[:, 4], u_s12[:, 4]], dim=1)
        u_inst = torch.cat([suf[:, 0:3], suf[:, 6:7]], dim=1)
    else:
        u2_raw = empty
        arx_pred = empty
        u_inst = empty

    if use_stein:
        g_tr = (1.0 - 1.5 * impact * r2_trend.square()).clamp(0.0, 1.0) * (1.0 - m_sust)
        u_sd = ((sd0 - 1.40) / 1.20).clamp(0.0, 1.0)
        s_burst = u_sd * u_sd * (3.0 - 2.0 * u_sd) * g_tr * (1.0 - snr).square()

        a_amax = a.abs().amax(dim=(1, 2)).unsqueeze(1)
        d5_mean = (a[:, 4] - a[:, :4].mean(dim=1)).mean(dim=-1, keepdim=True)
        sync = (
            torch.tanh(1.5 * d5_mean)
            .view(b, c)
            .mean(dim=1, keepdim=True)
            .abs()
            .expand(-1, c)
            .reshape(-1, 1)
        )
        c_sync = ((sync - 0.28) / 0.32).clamp(0.0, 1.0)
        g_mod = 1.0 / (1.0 + (a_amax / 4.0).pow(4))
        w_rev = (
            time_grid * c_sync * g_mod * (v_bet / (v_bet + curve + 1e-5)) * g_tr
            if c > 1
            else torch.zeros((n, h), dtype=zt.dtype, device=zt.device)
        )
        z_old4 = z[:, :4].mean(dim=1)
        z_last = z[:, -1]

        rec_tr = a[:, 4]
        yy = a[:, 3:].reshape(n, 2, 24, -1).mean(dim=3)
        up_e = ((yy - 5.0) / 1.5).clamp(0.0, 1.0)
        un_e = ((-yy - 5.0) / 1.5).clamp(0.0, 1.0)
        act = up_e * up_e * (3.0 - 2.0 * up_e) - un_e * un_e * (3.0 - 2.0 * un_e)
        ss = act.mean(dim=-1)
        end_a = act[:, 1, -4:].mean(dim=1, keepdim=True)
        w_carry = (ss[:, :1] * ss[:, 1:]).relu() * (ss[:, 1:] * end_a).relu()

        u_d5 = ((sust - 5.5) / 3.0).clamp(0.0, 1.0)
        w_d5 = u_d5 * u_d5 * (3.0 - 2.0 * u_d5)
        d5_dir = d5_g.sign()
        d5_lvl_z = (d5_dir * sust - mu0) / sd0

        old = a[:, :-1].abs().amax(dim=(1, 2)).unsqueeze(1)
        sup_h = rec_tr.reshape(n, 24, -1).mean(dim=2)[:, -4:]
        lvl = (
            sup_h.amin(dim=1, keepdim=True).relu()
            - (-sup_h).amin(dim=1, keepdim=True).relu()
        )
        strength = ((lvl.abs() - old.clamp_min(5.5)).relu() / 4.0).square()
        support = (lvl.abs() / (rec_tr.abs().amax(dim=1, keepdim=True) + 1e-5)).square()
        on_w = support * strength / (1.0 + strength)
        on_dir = lvl.sign()
        on_lvl_z = (lvl - mu0) / sd0
        hazard = sup_h.diff(dim=1).square().mean(dim=1, keepdim=True) / (
            lvl.square() + 1e-4
        )
        on_w_time = on_w / (1.0 + 24.0 * hazard * time_grid)
    else:
        g_tr = empty
        s_burst = empty
        w_rev = empty
        z_old4 = empty
        z_last = empty
        w_carry = empty
        w_d5 = empty
        d5_dir = empty
        d5_lvl_z = empty
        on_w_time = empty
        on_dir = empty
        on_lvl_z = empty

    return (
        mu0,
        sd0,
        dc,
        wave_gf,
        w_mean,
        u_edge,
        u_1h,
        curve,
        snr,
        trend_proj,
        level_last,
        ctx_in,
        st_base,
        m_sust,
        g_prot,
        c5,
        dct5,
        w_amp_tpl,
        w_ph_tpl,
        wpt_mu,
        wpt_var,
        wpt_flat,
        u2_raw,
        arx_pred,
        u_inst,
        g_tr,
        s_burst,
        w_rev,
        z_old4,
        z_last,
        w_carry,
        w_d5,
        d5_dir,
        d5_lvl_z,
        on_w_time,
        on_dir,
        on_lvl_z,
    )


@_maybe_jit
def _fused_core_kwg(
    mu0: torch.Tensor,
    sd0: torch.Tensor,
    dc: torch.Tensor,
    wave_gf: torch.Tensor,
    w_mean: torch.Tensor,
    u_edge: torch.Tensor,
    u_1h: torch.Tensor,
    curve: torch.Tensor,
    snr: torch.Tensor,
    trend_proj: torch.Tensor,
    level_last: torch.Tensor,
    ctx_in: torch.Tensor,
    st_base: torch.Tensor,
    m_sust: torch.Tensor,
    g_prot: torch.Tensor,
    c5: torch.Tensor,
    dct5: torch.Tensor,
    w_amp_tpl: torch.Tensor,
    w_ph_tpl: torch.Tensor,
    wpt_mu: torch.Tensor,
    wpt_var: torch.Tensor,
    wpt_flat: torch.Tensor,
    u2_raw: torch.Tensor,
    arx_pred: torch.Tensor,
    u_inst: torch.Tensor,
    g_tr: torch.Tensor,
    s_burst: torch.Tensor,
    w_rev: torch.Tensor,
    z_old4: torch.Tensor,
    z_last: torch.Tensor,
    w_carry: torch.Tensor,
    w_d5: torch.Tensor,
    d5_dir: torch.Tensor,
    d5_lvl_z: torch.Tensor,
    on_w_time: torch.Tensor,
    on_dir: torch.Tensor,
    on_lvl_z: torch.Tensor,
    phi_trig: torch.Tensor,
    cheb_k_t: torch.Tensor,
    w16: torch.Tensor,
    time_grid: torch.Tensor,
    ctx_w1: torch.Tensor,
    ctx_b1: torch.Tensor,
    ctx_w2: torch.Tensor,
    ctx_b2: torch.Tensor,
    lvl_day_logits: torch.Tensor,
    koop_enc_w: torch.Tensor,
    koop_dec_w: torch.Tensor,
    dct_u_w: torch.Tensor,
    dct_v_w: torch.Tensor,
    k11: torch.Tensor,
    k12: torch.Tensor,
    k21: torch.Tensor,
    k22: torch.Tensor,
    tau_r: torch.Tensor,
    vel_basis: torch.Tensor,
    wpt_u_w: torch.Tensor,
    wpt_v_w: torch.Tensor,
    wpt_stencil: torch.Tensor,
    wpt_lams: torch.Tensor,
    wpt_alphas: torch.Tensor,
    c_wpt: torch.Tensor,
    w01_t: torch.Tensor,
    bridge_w1: torch.Tensor,
    bridge_w2: torch.Tensor,
    pf_basis: torch.Tensor,
    c_u: torch.Tensor,
    c_br: torch.Tensor,
    st_w1: torch.Tensor,
    st_b1: torch.Tensor,
    st_w2: torch.Tensor,
    st_b2: torch.Tensor,
    fade_ac: torch.Tensor,
    fade_dc: torch.Tensor,
    b: int,
    c: int,
    h: int,
    k_b: int,
    r_koop: int,
    r_dct: int,
    r_wpt: int,
    is_train: bool,
    probe: int = 0,
) -> torch.Tensor:
    n = b * c
    sd2 = sd0.square()
    c_gate = sd2 / (sd2 + 0.05)

    ctx_h = F.silu(F.linear(ctx_in, ctx_w1, ctx_b1))
    if is_train:
        ctx_h = F.dropout(ctx_h, p=0.15, training=True)
    ctx_all = F.linear(ctx_h, ctx_w2, ctx_b2)
    i1 = 8
    i2 = i1 + 17 + r_dct
    i3 = i2 + r_wpt + 3
    l_ctx = ctx_all[:, :i1]
    k_out = ctx_all[:, i1:i2]
    wc = ctx_all[:, i2:i3]
    bg = ctx_all[:, i3:]

    dw_l = torch.softmax(lvl_day_logits + l_ctx[:, 3:8], dim=1)
    dc_eq = (dc * dw_l).sum(dim=1, keepdim=True)
    w_edge = 0.65 * torch.sigmoid(l_ctx[:, 0:1])
    w_rec = 0.25 * torch.sigmoid(l_ctx[:, 1:2] - 0.5)
    pred_dc = (
        (1.0 - w_edge - w_rec) * dc_eq
        + w_edge * u_edge
        + w_rec * u_1h
        + 0.18 * torch.tanh(l_ctx[:, 2:3]) * trend_proj
    )
    wave_eq = (wave_gf * dw_l.unsqueeze(-1)).sum(dim=1)

    env_c = k_out[:, :6]
    vel_c = k_out[:, 6:12]
    g_eig1 = k_out[:, 12:13]
    g_eig2 = k_out[:, 13:14]
    g_ray = k_out[:, 14:15]
    g_dct = k_out[:, 15:16]
    g_dc2 = k_out[:, 16:17]
    g_dct_r = k_out[:, 17:]

    c_eq_k = (c5 * dw_l.unsqueeze(-1)).sum(dim=1)
    env_d = 0.35 * torch.tanh(env_c @ cheb_k_t)
    c_env_delta = torch.cat([env_d * c_eq_k[:, :k_b], env_d * c_eq_k[:, k_b:]], dim=1)

    c5_in = F.dropout(c5, p=0.10, training=True) if is_train else c5
    s5 = F.linear(c5_in, koop_enc_w).view(n, 5, r_koop, 2)
    s_mu = s5.mean(dim=1, keepdim=True)
    ds = s5 - s_mu
    d5x = ds[:, 4, :, 0]
    d5y = ds[:, 4, :, 1]
    e1x = k11 * d5x - k12 * d5y
    e1y = k12 * d5x + k11 * d5y
    d4x = ds[:, 3, :, 0]
    d4y = ds[:, 3, :, 1]
    e2x = k21 * d4x - k22 * d4y
    e2y = k22 * d4x + k21 * d4y
    if probe == 2:
        # Retain the two lag weights and empirical branch but use identity transitions.
        e1x, e1y, e2x, e2y = d5x, d5y, d4x, d4y
    dp = ds[:, :4]
    dn = ds[:, 1:]
    lam_emp = (
        ((dn * dp).sum(dim=(1, 3)) / ((dp * dp).sum(dim=(1, 3)) + tau_r))
        .clamp(-0.85, 0.85)
        .unsqueeze(-1)
    )
    if probe == 3:
        lam_emp = torch.zeros_like(lam_emp)
    s_dyn = (
        (0.55 * torch.sigmoid(g_eig1)).unsqueeze(-1) * torch.stack([e1x, e1y], dim=-1)
        + (0.25 * torch.tanh(g_eig2)).unsqueeze(-1) * torch.stack([e2x, e2y], dim=-1)
        + (0.45 * torch.sigmoid(g_ray)).unsqueeze(-1) * (lam_emp * ds[:, 4])
    ).reshape(n, 2 * r_koop)

    dct_w = (
        (sd2 / (sd2 + 0.12))
        * torch.sigmoid(g_dct + 0.8)
        * (0.42 + 0.58 * (1.0 - snr) * torch.sigmoid(g_dc2 + 0.5))
    )
    dct_in = F.dropout(dct5, p=0.25, training=True) if is_train else dct5
    c_dct = dct_w * F.linear(
        (1.0 + 0.5 * torch.tanh(g_dct_r)) * F.linear(dct_in, dct_u_w), dct_v_w
    )
    y_dct = c_dct @ phi_trig
    y_dct_lim = torch.where(
        y_dct < 0.0, y_dct / (1.0 + g_prot * ((-y_dct).relu() / c_wpt).square()), y_dct
    )
    if probe == 1:
        s_dyn = torch.zeros_like(s_dyn)
    if probe == 4:
        y_dct_lim = torch.zeros_like(y_dct_lim)
    y_koop_delta = (
        c_env_delta + c_gate * F.linear(s_dyn, koop_dec_w)
    ) @ phi_trig + y_dct_lim

    vel_delta = c_gate * (
        ((0.45 * torch.tanh(vel_c[:, :3])) @ vel_basis) * w_amp_tpl
        + ((0.45 * torch.tanh(vel_c[:, 3:6])) @ vel_basis) * w_ph_tpl
    )
    pred = wave_eq + pred_dc + y_koop_delta + vel_delta

    g_self = wc[:, :r_wpt]
    gw = wc[:, r_wpt : r_wpt + 1]
    gc = wc[:, r_wpt + 1 : r_wpt + 2]
    g_sh = wc[:, r_wpt + 2 : r_wpt + 3]
    wpt_in = F.dropout(wpt_flat, p=0.25, training=True) if is_train else wpt_flat
    z_p = F.linear(wpt_in, wpt_u_w)
    z_p = (
        wpt_stencil[0] * torch.roll(z_p, shifts=1, dims=1)
        + wpt_stencil[1] * z_p
        + wpt_stencil[2] * torch.roll(z_p, shifts=-1, dims=1)
    )
    gs_2 = (1.0 + 0.5 * torch.tanh(g_self)).repeat(2, 1).unsqueeze(1)
    dw_2 = F.linear(gs_2 * z_p, wpt_v_w).view(2, n, h // 16, 16)
    wiener_p = (
        (
            (sd2 / (sd2 + 0.12))
            * torch.sigmoid(gw + 1.0)
            * (0.42 + 0.58 * (1.0 - snr) * torch.sigmoid(gc + 0.5))
        )
        .unsqueeze(0)
        .unsqueeze(-1)
    )
    w_sh = (
        wpt_alphas
        * (wpt_mu.square() / (wpt_mu.square() + wpt_lams * wpt_var + 1e-4) - 1.0)
        * wpt_mu
    )
    if probe == 6:
        dw_2 = torch.zeros_like(dw_2)
    if probe == 7:
        w_sh = torch.zeros_like(w_sh)
    w_tot = wiener_p * dw_2 + torch.sigmoid(g_sh).unsqueeze(0).unsqueeze(-1) * w_sh
    y_2 = torch.matmul(w_tot, w16).reshape(2, n, h)
    y_wpt = 0.5 * (y_2[0] + torch.roll(y_2[1], shifts=-8, dims=-1))
    if probe == 5:
        y_wpt = torch.zeros_like(y_wpt)
    if probe == 8:
        y_wpt = y_2[0]
    if probe == 9:
        y_wpt = torch.roll(y_2[1], shifts=-8, dims=-1)
    y_wpt = y_wpt - y_wpt.mean(dim=1, keepdim=True)
    pred = pred + torch.where(
        y_wpt < 0.0, y_wpt / (1.0 + g_prot * ((-y_wpt).relu() / c_wpt).square()), y_wpt
    )

    u2 = torch.where(
        u2_raw < 0.0,
        u2_raw / (1.0 + g_prot * ((-u2_raw).relu() / c_u).square()),
        u2_raw,
    )
    hb = torch.cat([u2 @ w01_t, dc, u_inst, arx_pred], dim=1)
    bh = F.silu(F.linear(hb, bridge_w1))
    if is_train:
        bh = F.dropout(bh, p=0.20, training=True)
    bc = (sd2 / (sd2 + 0.06)) * (2.0 * torch.sigmoid(bg)) * F.linear(bh, bridge_w2)
    d_br = bc[:, :6] @ pf_basis + 0.30 * bc[:, 6:7]
    pred = pred + torch.where(
        d_br < 0.0, d_br / (1.0 + g_prot * ((-d_br).relu() / c_br).square()), d_br
    )

    st_in = torch.cat(
        [st_base[:, :8], pred.mean(dim=1, keepdim=True), st_base[:, 8:]], dim=1
    )
    st_h = F.silu(F.linear(st_in, st_w1, st_b1))
    if is_train:
        st_h = F.dropout(st_h, p=0.15, training=True)
    st_out = F.linear(st_h, st_w2, st_b2)
    rate = 3.0 + 8.0 * torch.sigmoid(st_out[:, 2:3])
    near = (u_1h - level_last) / (1.0 + rate * time_grid).square()
    tpl_w = torch.sigmoid(st_out[:, 3:4] + 1.5 * snr)
    other_nr = tpl_w * w_mean + 0.4 * level_last + near
    reliability = (1.0 - snr).square() * torch.sigmoid(st_out[:, 0:1] + 0.4)
    diff_nr = other_nr - pred
    dc_tgt = (1.0 - s_burst) * other_nr.mean(dim=1, keepdim=True)
    rel_dc = torch.maximum(
        reliability * torch.sigmoid(st_out[:, 1:2] + 0.5), 0.75 * s_burst
    )
    pred = (
        pred
        + fade_ac * reliability * (diff_nr - diff_nr.mean(dim=1, keepdim=True))
        + fade_dc * rel_dc * g_tr * (dc_tgt - pred.mean(dim=1, keepdim=True))
    )
    risk = (pred - w_mean).square().mean(dim=1, keepdim=True) / (
        1.04 - curve + 0.01 / (sd2 + 1e-5)
    )
    odds = risk.square() / (1.0 + risk.square())
    group = odds.view(b, c).mean(dim=1, keepdim=True)
    df_fac = float(max(c - 2, 1)) / float(max(c, 3))
    js_raw = ((group - 0.28 * df_fac) / 0.20).clamp(0.0, 1.0)
    common = (0.82 * js_raw * js_raw * (3.0 - 2.0 * js_raw)).expand(-1, c).reshape(
        -1, 1
    ) * (1.0 - m_sust)
    pred = (1.0 - common) * pred + common * (w_mean + 0.12 * level_last)
    if c > 1:
        pred = pred + w_rev * (z_old4 - pred)
    pred = pred + w_carry * (z_last - pred)
    gap_d5 = d5_lvl_z - pred.mean(dim=1, keepdim=True)
    pred = pred + w_d5 * (d5_dir * (d5_dir * gap_d5).relu())
    gap_on = on_lvl_z - pred.mean(dim=1, keepdim=True)
    pred = pred + on_w_time * (on_dir * (on_dir * gap_on).relu())
    return (pred * sd0 + mu0).reshape(b, c, h).transpose(1, 2)


@_maybe_jit
def _stein_consensus_impl(
    pred: torch.Tensor,
    st_out: torch.Tensor,
    w_mean: torch.Tensor,
    level_last: torch.Tensor,
    u_1h: torch.Tensor,
    snr: torch.Tensor,
    curve: torch.Tensor,
    sd0: torch.Tensor,
    m_sust: torch.Tensor,
    g_tr: torch.Tensor,
    s_burst: torch.Tensor,
    w_rev: torch.Tensor,
    z_old4: torch.Tensor,
    z_last: torch.Tensor,
    w_carry: torch.Tensor,
    w_d5: torch.Tensor,
    d5_dir: torch.Tensor,
    d5_lvl_z: torch.Tensor,
    on_w_time: torch.Tensor,
    on_dir: torch.Tensor,
    on_lvl_z: torch.Tensor,
    time_grid: torch.Tensor,
    t0: torch.Tensor,
    beta_ac_raw: torch.Tensor,
    beta_dc_raw: torch.Tensor,
    b: int,
    c: int,
) -> torch.Tensor:
    sd2 = sd0.square()
    rate = 3.0 + 8.0 * torch.sigmoid(st_out[:, 2:3])
    near = (u_1h - level_last) / (1.0 + rate * time_grid).square()
    tpl_w = torch.sigmoid(st_out[:, 3:4] + 1.5 * snr)
    other_nr = tpl_w * w_mean + 0.4 * level_last + near
    reliability = (1.0 - snr).square() * torch.sigmoid(st_out[:, 0:1] + 0.4)
    diff_nr = other_nr - pred
    dc_tgt = (1.0 - s_burst) * other_nr.mean(dim=1, keepdim=True)
    rel_dc = torch.maximum(
        reliability * torch.sigmoid(st_out[:, 1:2] + 0.5), 0.75 * s_burst
    )
    t0_nz = t0.clamp_min(1e-12)
    m_nz = (t0 > 0.0).to(t0.dtype)
    fade_ac = (m_nz * t0_nz.pow(0.8 + 1.4 * torch.sigmoid(beta_ac_raw))).unsqueeze(0)
    fade_dc = (m_nz * t0_nz.pow(0.9 + 1.4 * torch.sigmoid(beta_dc_raw))).unsqueeze(0)
    pred = (
        pred
        + fade_ac * reliability * (diff_nr - diff_nr.mean(dim=1, keepdim=True))
        + fade_dc * rel_dc * g_tr * (dc_tgt - pred.mean(dim=1, keepdim=True))
    )
    risk = (pred - w_mean).square().mean(dim=1, keepdim=True) / (
        1.04 - curve + 0.01 / (sd2 + 1e-5)
    )
    odds = risk.square() / (1.0 + risk.square())
    group = odds.view(b, c).mean(dim=1, keepdim=True)
    df_fac = float(max(c - 2, 1)) / float(max(c, 3))
    js_raw = ((group - 0.28 * df_fac) / 0.20).clamp(0.0, 1.0)
    common = (0.82 * js_raw * js_raw * (3.0 - 2.0 * js_raw)).expand(-1, c).reshape(
        -1, 1
    ) * (1.0 - m_sust)
    pred = (1.0 - common) * pred + common * (w_mean + 0.12 * level_last)
    if c > 1:
        pred = pred + w_rev * (z_old4 - pred)
    pred = pred + w_carry * (z_last - pred)
    gap_d5 = d5_lvl_z - pred.mean(dim=1, keepdim=True)
    pred = pred + w_d5 * (d5_dir * (d5_dir * gap_d5).relu())
    gap_on = on_lvl_z - pred.mean(dim=1, keepdim=True)
    pred = pred + on_w_time * (on_dir * (on_dir * gap_on).relu())
    return pred


class KoopmanWPT(nn.Module):
    def __init__(
        self,
        h: int,
        arm: int = 3,
        use_koopman: bool = True,
        use_wpt: bool = True,
        use_bridge: bool = True,
        use_stein: bool = True,
    ):
        super().__init__()
        if h not in (144, 288) or arm != 3:
            raise ValueError("expected H = 144 or 288 and the full-width configuration")
        self.h = int(h)
        self.arm = int(arm)
        self.use_koopman = bool(use_koopman)
        self.use_wpt = bool(use_wpt)
        self.use_bridge = bool(use_bridge)
        self.use_stein = bool(use_stein)
        self.k_b = 32
        self.k_g = 192
        self.r_koop = 24
        self.r_dct = 28
        self.r_wpt = 16
        d_ctx = 18
        self._eval_cache = None
        self._eval_cache_key = None

        self.register_buffer(
            "time", torch.arange(1, h + 1, dtype=torch.float32) / float(h)
        )
        self.register_buffer("t0", torch.arange(h, dtype=torch.float32) / float(h))
        self.register_buffer(
            "u_back", torch.arange(2 * h, dtype=torch.float32).flip(0) / float(h)
        )
        self.register_buffer(
            "lin", torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0]) / math.sqrt(10.0)
        )
        self.register_buffer("phi_trig", _build_trig_basis(h, self.k_b))
        self.register_buffer("psi_dct5", _build_dct5_basis(h, self.k_g))
        w16 = _build_haar_wpt16_matrix()
        self.register_buffer("w16", w16)
        self.register_buffer("w16_t", w16.t().contiguous())
        self.register_buffer(
            "om_k",
            torch.arange(1, self.k_b + 1, dtype=torch.float32).unsqueeze(0)
            / float(self.k_b),
        )
        self.register_buffer(
            "cheb_k",
            _chebyshev(
                torch.arange(1, self.k_b + 1, dtype=torch.float32) / float(self.k_b),
                deg=6,
            ),
        )
        self.register_buffer("cheb_k_t", self.cheb_k.t().contiguous())
        self.register_buffer("suf_mat", _build_suffix_mat(h))
        self.register_buffer("m_cv", _build_m_cv())

        self.lvl_day_logits = nn.Parameter(torch.tensor([-1.4, -0.9, -0.4, 0.25, 1.35]))
        self.lvl_ctx = _mlp(d_ctx, 24, 8, init_std=0.01, drop=0.15)

        if use_koopman:
            self.koop_enc = nn.Linear(2 * self.k_b, 2 * self.r_koop, bias=False)
            self.koop_dec = nn.Linear(2 * self.r_koop, 2 * self.k_b, bias=False)
            nn.init.normal_(self.koop_enc.weight, std=0.04)
            nn.init.normal_(self.koop_dec.weight, std=0.008)
            self.koop_drop = nn.Dropout(0.10)
            self.dct_u = nn.Linear(self.k_g, self.r_dct, bias=False)
            self.dct_v = nn.Linear(self.r_dct, 2 * self.k_b, bias=False)
            nn.init.normal_(self.dct_u.weight, std=0.015)
            nn.init.normal_(self.dct_v.weight, std=0.015)
            self.dct_drop = nn.Dropout(0.25)
            self.koop_rho_raw = nn.Parameter(
                torch.full((self.r_koop,), _inv_sigmoid(0.55))
            )
            self.koop_theta = nn.Parameter(torch.linspace(0.05, 0.85, self.r_koop))
            self.koop_tau_raw = nn.Parameter(torch.full((self.r_koop,), -0.5))
            self.koop_ctx = _mlp(d_ctx, 24, 17 + self.r_dct, init_std=0.01, drop=0.15)
            self.vel_log_alpha = nn.Parameter(torch.tensor([1.0, 4.0, 14.0]).log())

        if use_wpt:
            self.wpt_u = nn.Linear(80, self.r_wpt, bias=False)
            self.wpt_v = nn.Linear(self.r_wpt, 16, bias=False)
            nn.init.normal_(self.wpt_u.weight, std=0.03)
            nn.init.normal_(self.wpt_v.weight, std=0.008)
            self.wpt_drop = nn.Dropout(0.25)
            self.wpt_stencil_raw = nn.Parameter(torch.tensor([-1.5, 2.0, -1.5]))
            self.wpt_log_lam = nn.Parameter(torch.linspace(-1.2, -0.2, 16))
            self.wpt_alpha = nn.Parameter(torch.full((16,), 0.05))
            self.wpt_ctx = _mlp(d_ctx, 24, self.r_wpt + 3, init_std=0.01, drop=0.15)
            self.wpt_lim_raw = nn.Parameter(
                torch.tensor(_inv_sigmoid((1.20 - 0.80) / 1.80))
            )

        if use_bridge:
            poles = [1.5, 4.0, 10.0, 24.0, 60.0, 180.0]
            self.cs_log_ab = nn.Parameter(torch.tensor(poles).log())
            self.cs_log_af = nn.Parameter(torch.tensor(poles).log())
            self.bridge_mlp = _zero_bias_mlp(24, 32, 7, init_std=0.02, drop=0.20)
            self.bridge_gate = _mlp(d_ctx, 24, 7, init_std=0.01, drop=0.15)
            self.u_lim_raw = nn.Parameter(
                torch.tensor(_inv_sigmoid((2.00 - 1.30) / 1.70))
            )
            self.bridge_lim_raw = nn.Parameter(
                torch.tensor(_inv_sigmoid((0.85 - 0.55) / 1.40))
            )

        if use_stein:
            self.st_net = _mlp(13, 24, 4, init_std=0.01, drop=0.15)
            self.beta_ac_raw = nn.Parameter(
                torch.tensor(_inv_sigmoid((1.25 - 0.8) / 1.4))
            )
            self.beta_dc_raw = nn.Parameter(
                torch.tensor(_inv_sigmoid((1.60 - 0.9) / 1.4))
            )

    def _build_full_params(self):
        mods = [self.lvl_ctx, self.koop_ctx, self.wpt_ctx, self.bridge_gate]
        ctx_w1 = torch.cat([m[0].weight for m in mods], dim=0)
        ctx_b1 = torch.cat([m[0].bias for m in mods], dim=0)
        ctx_w2 = torch.block_diag(*[m[3].weight for m in mods])
        ctx_b2 = torch.cat([m[3].bias for m in mods], dim=0)
        rho = 0.96 * torch.sigmoid(self.koop_rho_raw)
        k11 = (rho * torch.cos(self.koop_theta)).view(1, self.r_koop)
        k12 = (rho * torch.sin(self.koop_theta)).view(1, self.r_koop)
        rho2 = rho * rho
        k21 = (rho2 * torch.cos(2.0 * self.koop_theta)).view(1, self.r_koop)
        k22 = (rho2 * torch.sin(2.0 * self.koop_theta)).view(1, self.r_koop)
        tau_r = (0.10 + F.softplus(self.koop_tau_raw)).view(1, self.r_koop)
        va = self.vel_log_alpha.clamp(-0.5, 4.5).exp().unsqueeze(1)
        vel_basis = 1.0 / (1.0 + va * self.time.unsqueeze(0)).square()
        wpt_stencil = torch.softmax(self.wpt_stencil_raw, dim=0)
        wpt_lams = self.wpt_log_lam.clamp(-3.0, 2.0).exp().view(1, 1, 1, 16)
        wpt_alphas = (0.35 * torch.tanh(self.wpt_alpha)).view(1, 1, 1, 16)
        c_wpt = 0.80 + 1.80 * torch.sigmoid(self.wpt_lim_raw)
        ab = self.cs_log_ab.clamp(-0.5, 5.5).exp().unsqueeze(1)
        k_back = self.u_back.unsqueeze(0) * float(self.h)
        e0 = (1.0 / (1.0 + ab / float(self.h))).pow(k_back)
        w0 = e0 / (e0.sum(dim=1, keepdim=True) + 1e-6)
        e1 = (ab * self.u_back.unsqueeze(0)) * e0
        w1 = e1 / (e1.sum(dim=1, keepdim=True) + 1e-6)
        w01_t = torch.cat([w0, w1], dim=0).t()
        af = self.cs_log_af.clamp(-0.5, 5.5).exp().unsqueeze(1)
        pf_basis = (1.0 / (1.0 + af / float(self.h))).pow(
            self.time.unsqueeze(0) * float(self.h)
        )
        c_u = 1.30 + 1.70 * torch.sigmoid(self.u_lim_raw)
        c_br = 0.55 + 1.40 * torch.sigmoid(self.bridge_lim_raw)
        t0_nz = self.t0.clamp_min(1e-12)
        m_nz = (self.t0 > 0.0).to(self.t0.dtype)
        fade_ac = (
            m_nz * t0_nz.pow(0.8 + 1.4 * torch.sigmoid(self.beta_ac_raw))
        ).unsqueeze(0)
        fade_dc = (
            m_nz * t0_nz.pow(0.9 + 1.4 * torch.sigmoid(self.beta_dc_raw))
        ).unsqueeze(0)
        return (
            ctx_w1,
            ctx_b1,
            ctx_w2,
            ctx_b2,
            k11,
            k12,
            k21,
            k22,
            tau_r,
            vel_basis,
            wpt_stencil,
            wpt_lams,
            wpt_alphas,
            c_wpt,
            w01_t,
            pf_basis,
            c_u,
            c_br,
            fade_ac,
            fade_dc,
        )

    def _get_eval_cache(self):
        if any(p.is_inference() for p in self.parameters()):
            # Inference tensors have no version counter. Do not reuse stale weights.
            return tuple(t.contiguous() for t in self._build_full_params())
        key = (
            self.h,
            self.lvl_day_logits.device,
            self.lvl_day_logits.dtype,
            tuple((id(p), p.data_ptr(), p._version) for p in self.parameters()),
        )
        if self._eval_cache_key != key:
            with torch.no_grad():
                self._eval_cache = tuple(
                    t.contiguous() for t in self._build_full_params()
                )
                self._eval_cache_key = key
        return self._eval_cache

    def forward(self, x: torch.Tensor, probe: int = 0) -> torch.Tensor:
        if x.dim() != 3 or x.shape[1] != self.h * 5 or not x.shape[0] or not x.shape[2]:
            raise ValueError("expected a non-empty [batch, 5H, channels] history")
        if x.dtype != torch.float32:
            raise TypeError("expected FP32 input")
        if probe and (
            self.training
            or torch.is_grad_enabled()
            or probe not in range(len(PROBES))
            or not (
                self.use_koopman and self.use_wpt and self.use_bridge and self.use_stein
            )
        ):
            raise ValueError(
                "probes require the complete model under eval() and no_grad()"
            )
        b, _, c = x.shape
        h = self.h
        n = b * c
        k_b = self.k_b
        (
            mu0,
            sd0,
            dc,
            wave_gf,
            w_mean,
            u_edge,
            u_1h,
            curve,
            snr,
            trend_proj,
            level_last,
            ctx_in,
            st_base,
            m_sust,
            g_prot,
            c5,
            dct5,
            w_amp_tpl,
            w_ph_tpl,
            wpt_mu,
            wpt_var,
            wpt_flat,
            u2_raw,
            arx_pred,
            u_inst,
            g_tr,
            s_burst,
            w_rev,
            z_old4,
            z_last,
            w_carry,
            w_d5,
            d5_dir,
            d5_lvl_z,
            on_w_time,
            on_dir,
            on_lvl_z,
        ) = _preproc_kwg(
            x,
            self.lin,
            self.time,
            self.phi_trig,
            self.psi_dct5,
            self.w16_t,
            self.om_k,
            self.suf_mat,
            self.m_cv,
            h,
            k_b,
            self.use_koopman,
            self.use_wpt,
            self.use_bridge,
            self.use_stein,
        )

        if self.use_koopman and self.use_wpt and self.use_bridge and self.use_stein:
            if (not self.training) and (not torch.is_grad_enabled()):
                (
                    ctx_w1,
                    ctx_b1,
                    ctx_w2,
                    ctx_b2,
                    k11,
                    k12,
                    k21,
                    k22,
                    tau_r,
                    vel_basis,
                    wpt_stencil,
                    wpt_lams,
                    wpt_alphas,
                    c_wpt,
                    w01_t,
                    pf_basis,
                    c_u,
                    c_br,
                    fade_ac,
                    fade_dc,
                ) = self._get_eval_cache()
                return _fused_core_kwg(
                    mu0,
                    sd0,
                    dc,
                    wave_gf,
                    w_mean,
                    u_edge,
                    u_1h,
                    curve,
                    snr,
                    trend_proj,
                    level_last,
                    ctx_in,
                    st_base,
                    m_sust,
                    g_prot,
                    c5,
                    dct5,
                    w_amp_tpl,
                    w_ph_tpl,
                    wpt_mu,
                    wpt_var,
                    wpt_flat,
                    u2_raw,
                    arx_pred,
                    u_inst,
                    g_tr,
                    s_burst,
                    w_rev,
                    z_old4,
                    z_last,
                    w_carry,
                    w_d5,
                    d5_dir,
                    d5_lvl_z,
                    on_w_time,
                    on_dir,
                    on_lvl_z,
                    self.phi_trig,
                    self.cheb_k_t,
                    self.w16,
                    self.time,
                    ctx_w1,
                    ctx_b1,
                    ctx_w2,
                    ctx_b2,
                    self.lvl_day_logits.detach(),
                    self.koop_enc.weight.detach(),
                    self.koop_dec.weight.detach(),
                    self.dct_u.weight.detach(),
                    self.dct_v.weight.detach(),
                    k11,
                    k12,
                    k21,
                    k22,
                    tau_r,
                    vel_basis,
                    self.wpt_u.weight.detach(),
                    self.wpt_v.weight.detach(),
                    wpt_stencil,
                    wpt_lams,
                    wpt_alphas,
                    c_wpt,
                    w01_t,
                    self.bridge_mlp[0].weight.detach(),
                    self.bridge_mlp[3].weight.detach(),
                    pf_basis,
                    c_u,
                    c_br,
                    self.st_net[0].weight.detach(),
                    self.st_net[0].bias.detach(),
                    self.st_net[3].weight.detach(),
                    self.st_net[3].bias.detach(),
                    fade_ac,
                    fade_dc,
                    b,
                    c,
                    h,
                    k_b,
                    self.r_koop,
                    self.r_dct,
                    self.r_wpt,
                    False,
                    probe,
                )
            (
                ctx_w1,
                ctx_b1,
                ctx_w2,
                ctx_b2,
                k11,
                k12,
                k21,
                k22,
                tau_r,
                vel_basis,
                wpt_stencil,
                wpt_lams,
                wpt_alphas,
                c_wpt,
                w01_t,
                pf_basis,
                c_u,
                c_br,
                fade_ac,
                fade_dc,
            ) = self._build_full_params()
            return _fused_core_kwg(
                mu0,
                sd0,
                dc,
                wave_gf,
                w_mean,
                u_edge,
                u_1h,
                curve,
                snr,
                trend_proj,
                level_last,
                ctx_in,
                st_base,
                m_sust,
                g_prot,
                c5,
                dct5,
                w_amp_tpl,
                w_ph_tpl,
                wpt_mu,
                wpt_var,
                wpt_flat,
                u2_raw,
                arx_pred,
                u_inst,
                g_tr,
                s_burst,
                w_rev,
                z_old4,
                z_last,
                w_carry,
                w_d5,
                d5_dir,
                d5_lvl_z,
                on_w_time,
                on_dir,
                on_lvl_z,
                self.phi_trig,
                self.cheb_k_t,
                self.w16,
                self.time,
                ctx_w1,
                ctx_b1,
                ctx_w2,
                ctx_b2,
                self.lvl_day_logits,
                self.koop_enc.weight,
                self.koop_dec.weight,
                self.dct_u.weight,
                self.dct_v.weight,
                k11,
                k12,
                k21,
                k22,
                tau_r,
                vel_basis,
                self.wpt_u.weight,
                self.wpt_v.weight,
                wpt_stencil,
                wpt_lams,
                wpt_alphas,
                c_wpt,
                w01_t,
                self.bridge_mlp[0].weight,
                self.bridge_mlp[3].weight,
                pf_basis,
                c_u,
                c_br,
                self.st_net[0].weight,
                self.st_net[0].bias,
                self.st_net[3].weight,
                self.st_net[3].bias,
                fade_ac,
                fade_dc,
                b,
                c,
                h,
                k_b,
                self.r_koop,
                self.r_dct,
                self.r_wpt,
                self.training,
            )

        sd2 = sd0.square()
        c_gate = sd2 / (sd2 + 0.05)
        l_ctx = self.lvl_ctx(ctx_in)
        dw_l = torch.softmax(self.lvl_day_logits + l_ctx[:, 3:8], dim=1)
        dc_eq = (dc * dw_l).sum(dim=1, keepdim=True)
        w_edge = 0.65 * torch.sigmoid(l_ctx[:, 0:1])
        w_rec = 0.25 * torch.sigmoid(l_ctx[:, 1:2] - 0.5)
        pred_dc = (
            (1.0 - w_edge - w_rec) * dc_eq
            + w_edge * u_edge
            + w_rec * u_1h
            + 0.18 * torch.tanh(l_ctx[:, 2:3]) * trend_proj
        )
        pred = (wave_gf * dw_l.unsqueeze(-1)).sum(dim=1) + pred_dc

        if self.use_koopman:
            k_out = self.koop_ctx(ctx_in)
            env_c = k_out[:, :6]
            vel_c = k_out[:, 6:12]
            g_eig1, g_eig2, g_ray = k_out[:, 12:13], k_out[:, 13:14], k_out[:, 14:15]
            g_dct, g_dc2 = k_out[:, 15:16], k_out[:, 16:17]
            g_dct_r = k_out[:, 17:]
            c_eq_k = (c5 * dw_l.unsqueeze(-1)).sum(dim=1)
            env_d = 0.35 * torch.tanh(env_c @ self.cheb_k_t)
            c_env_delta = torch.cat(
                [env_d * c_eq_k[:, :k_b], env_d * c_eq_k[:, k_b:]], dim=1
            )
            s5 = self.koop_enc(self.koop_drop(c5)).view(n, 5, self.r_koop, 2)
            ds = s5 - s5.mean(dim=1, keepdim=True)
            rho = 0.96 * torch.sigmoid(self.koop_rho_raw)
            k11 = (rho * torch.cos(self.koop_theta)).view(1, self.r_koop)
            k12 = (rho * torch.sin(self.koop_theta)).view(1, self.r_koop)
            rho2 = rho * rho
            k21 = (rho2 * torch.cos(2.0 * self.koop_theta)).view(1, self.r_koop)
            k22 = (rho2 * torch.sin(2.0 * self.koop_theta)).view(1, self.r_koop)
            tau_r = (0.10 + F.softplus(self.koop_tau_raw)).view(1, self.r_koop)
            d5x = ds[:, 4, :, 0]
            d5y = ds[:, 4, :, 1]
            e1x = k11 * d5x - k12 * d5y
            e1y = k12 * d5x + k11 * d5y
            d4x = ds[:, 3, :, 0]
            d4y = ds[:, 3, :, 1]
            e2x = k21 * d4x - k22 * d4y
            e2y = k22 * d4x + k21 * d4y
            dp = ds[:, :4]
            dn = ds[:, 1:]
            lam_emp = (
                ((dn * dp).sum(dim=(1, 3)) / ((dp * dp).sum(dim=(1, 3)) + tau_r))
                .clamp(-0.85, 0.85)
                .unsqueeze(-1)
            )
            s_dyn = (
                (0.55 * torch.sigmoid(g_eig1)).unsqueeze(-1)
                * torch.stack([e1x, e1y], dim=-1)
                + (0.25 * torch.tanh(g_eig2)).unsqueeze(-1)
                * torch.stack([e2x, e2y], dim=-1)
                + (0.45 * torch.sigmoid(g_ray)).unsqueeze(-1) * (lam_emp * ds[:, 4])
            ).reshape(n, 2 * self.r_koop)
            dct_w = (
                (sd2 / (sd2 + 0.12))
                * torch.sigmoid(g_dct + 0.8)
                * (0.42 + 0.58 * (1.0 - snr) * torch.sigmoid(g_dc2 + 0.5))
            )
            c_dct = dct_w * self.dct_v(
                (1.0 + 0.5 * torch.tanh(g_dct_r)) * self.dct_u(self.dct_drop(dct5))
            )
            y_dct = c_dct @ self.phi_trig
            c_dct_l = (
                (0.80 + 1.80 * torch.sigmoid(self.wpt_lim_raw))
                if self.use_wpt
                else torch.tensor(1.40, device=y_dct.device, dtype=y_dct.dtype)
            )
            y_koop_delta = (
                c_env_delta + c_gate * self.koop_dec(s_dyn)
            ) @ self.phi_trig + _lorentz_neg_limit(y_dct, c_dct_l, g_prot)
            va = self.vel_log_alpha.clamp(-0.5, 4.5).exp().unsqueeze(1)
            vel_basis = 1.0 / (1.0 + va * self.time.unsqueeze(0)).square()
            vel_delta = c_gate * (
                ((0.45 * torch.tanh(vel_c[:, :3])) @ vel_basis) * w_amp_tpl
                + ((0.45 * torch.tanh(vel_c[:, 3:6])) @ vel_basis) * w_ph_tpl
            )
            pred = pred + y_koop_delta + vel_delta

        if self.use_wpt:
            wc = self.wpt_ctx(ctx_in)
            g_self = wc[:, : self.r_wpt]
            gw = wc[:, self.r_wpt : self.r_wpt + 1]
            gc = wc[:, self.r_wpt + 1 : self.r_wpt + 2]
            g_sh = wc[:, self.r_wpt + 2 : self.r_wpt + 3]
            st_w = torch.softmax(self.wpt_stencil_raw, dim=0)
            z_p = self.wpt_u(self.wpt_drop(wpt_flat))
            z_p = (
                st_w[0] * torch.roll(z_p, shifts=1, dims=1)
                + st_w[1] * z_p
                + st_w[2] * torch.roll(z_p, shifts=-1, dims=1)
            )
            gs_2 = (1.0 + 0.5 * torch.tanh(g_self)).repeat(2, 1).unsqueeze(1)
            dw_2 = self.wpt_v(gs_2 * z_p).view(2, n, h // 16, 16)
            wiener_p = (
                (
                    (sd2 / (sd2 + 0.12))
                    * torch.sigmoid(gw + 1.0)
                    * (0.42 + 0.58 * (1.0 - snr) * torch.sigmoid(gc + 0.5))
                )
                .unsqueeze(0)
                .unsqueeze(-1)
            )
            lams = self.wpt_log_lam.clamp(-3.0, 2.0).exp().view(1, 1, 1, 16)
            alphas = (0.35 * torch.tanh(self.wpt_alpha)).view(1, 1, 1, 16)
            w_sh = (
                alphas
                * (wpt_mu.square() / (wpt_mu.square() + lams * wpt_var + 1e-4) - 1.0)
                * wpt_mu
            )
            w_tot = (
                wiener_p * dw_2 + torch.sigmoid(g_sh).unsqueeze(0).unsqueeze(-1) * w_sh
            )
            y_2 = torch.matmul(w_tot, self.w16).reshape(2, n, h)
            y_wpt = 0.5 * (y_2[0] + torch.roll(y_2[1], shifts=-8, dims=-1))
            y_wpt = y_wpt - y_wpt.mean(dim=1, keepdim=True)
            c_wpt = 0.80 + 1.80 * torch.sigmoid(self.wpt_lim_raw)
            pred = pred + _lorentz_neg_limit(y_wpt, c_wpt, g_prot)

        if self.use_bridge:
            bg = self.bridge_gate(ctx_in)
            ab = self.cs_log_ab.clamp(-0.5, 5.5).exp().unsqueeze(1)
            k_back = self.u_back.unsqueeze(0) * float(h)
            e0 = (1.0 / (1.0 + ab / float(h))).pow(k_back)
            w0 = e0 / (e0.sum(dim=1, keepdim=True) + 1e-6)
            e1 = (ab * self.u_back.unsqueeze(0)) * e0
            w1 = e1 / (e1.sum(dim=1, keepdim=True) + 1e-6)
            u2 = _lorentz_neg_limit(
                u2_raw, 1.30 + 1.70 * torch.sigmoid(self.u_lim_raw), g_prot
            )
            hb = torch.cat(
                [u2 @ torch.cat([w0, w1], dim=0).t(), dc, u_inst, arx_pred], dim=1
            )
            bc = (sd2 / (sd2 + 0.06)) * (2.0 * torch.sigmoid(bg)) * self.bridge_mlp(hb)
            af = self.cs_log_af.clamp(-0.5, 5.5).exp().unsqueeze(1)
            pf_basis = (1.0 / (1.0 + af / float(h))).pow(
                self.time.unsqueeze(0) * float(h)
            )
            d_br = bc[:, :6] @ pf_basis + 0.30 * bc[:, 6:7]
            c_br = 0.55 + 1.40 * torch.sigmoid(self.bridge_lim_raw)
            pred = pred + _lorentz_neg_limit(d_br, c_br, g_prot)

        if self.use_stein:
            st_in = torch.cat(
                [st_base[:, :8], pred.mean(dim=1, keepdim=True), st_base[:, 8:]], dim=1
            )
            ba = (
                self.beta_ac_raw.detach()
                if not torch.is_grad_enabled()
                else self.beta_ac_raw
            )
            bd = (
                self.beta_dc_raw.detach()
                if not torch.is_grad_enabled()
                else self.beta_dc_raw
            )
            pred = _stein_consensus_impl(
                pred,
                self.st_net(st_in),
                w_mean,
                level_last,
                u_1h,
                snr,
                curve,
                sd0,
                m_sust,
                g_tr,
                s_burst,
                w_rev,
                z_old4,
                z_last,
                w_carry,
                w_d5,
                d5_dir,
                d5_lvl_z,
                on_w_time,
                on_dir,
                on_lvl_z,
                self.time,
                self.t0,
                ba,
                bd,
                b,
                c,
            )

        return (pred * sd0 + mu0).reshape(b, c, h).transpose(1, 2)


def build(h: int = 144, omit=None):
    """Build the selected model. Omit one named group for a retrained ablation."""
    if omit not in (None, "M1", "M2", "M3", "M4"):
        raise ValueError("omit must be None, M1, M2, M3 or M4")
    return KoopmanWPT(
        h,
        use_koopman=omit != "M1",
        use_wpt=omit != "M2",
        use_bridge=omit != "M3",
        use_stein=omit != "M4",
    )

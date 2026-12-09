"""Train a pixel-domain EDM denoiser on streamed CT-RATE patches, optionally with frozen MAISI features as side information.

    torchrun --nproc_per_node=<gpus> -m ct_laboratory.learn.train <cfg.yml>      (single GPU: python -m ct_laboratory.learn.train cfg.yml)

Resumable: <out>/ckpt.pt is written every train.ckpt_every steps (model, EMA, optimiser, step) and reloaded on start.
Logs: <out>/log.jsonl (train loss, throughput, loader stats) and <out>/val.jsonl (EMA model: RMSE in HU per noise level on fixed
held-out CT-RATE valid patches, with the identity and, when MAISI is used, the naive MAISI estimate as baselines).
"""
import os, sys, json, time, copy, math, yaml, torch, torch.distributed as dist
from .unet3d import UNet3D
from .edm import EDMDenoiser, edm_loss
from .data import CTRateStream, fixed_val_patches


def build(cfg, device):
    m = cfg.get("maisi"); side = None; sc = None
    if m:
        from .maisi_features import MAISIFeatures, side_channels
        side = MAISIFeatures(m["weights_dir"], groups=m.get("groups", ("decoded", "enc", "dec", "unet")), t_table=m.get("t_table"), t_k=m.get("t_k", 1.0), device=device); sc = side_channels(side.groups)
    n = cfg.get("net", {}); net = UNet3D(channels=tuple(n.get("channels", (32, 64, 128, 192, 256, 256))), blocks=n.get("blocks", 2), attn_levels=tuple(n.get("attn_levels", (4, 5))),
                                          dropout=n.get("dropout", 0.0), side_channels=sc).to(device)
    return EDMDenoiser(net, sigma_data=cfg.get("sigma_data", 0.5), side=side), side


@torch.no_grad()
def validate(D, side, val, sigmas_hu, device, body_thr=-0.2):
    """RMSE (HU) of D(x + sigma n) per sigma; identity and naive-MAISI baselines."""
    g = torch.Generator(device=device).manual_seed(1234); res = {}
    for s in sigmas_hu:
        su = s / 1000.0; acc = dict(model=0.0, identity=0.0, maisi=0.0, model_body=0.0, n=0, nb=0)
        for i in range(val.shape[0]):
            x0 = val[i:i + 1].to(device).float(); xn = x0 + su * torch.randn(x0.shape, device=device, generator=g); sg = torch.full((1,), su, device=device)
            with torch.autocast("cuda", dtype=torch.bfloat16): y = D(xn, sg)
            e = (y.float() - x0) * 1000; b = x0 > body_thr; acc["model"] += e.pow(2).sum().item(); acc["model_body"] += e[b].pow(2).sum().item()
            acc["identity"] += ((xn - x0) * 1000).pow(2).sum().item(); acc["n"] += x0.numel(); acc["nb"] += b.sum().item()
            if side is not None: acc["maisi"] += ((side.last_xhat.float() - x0) * 1000).pow(2).sum().item()
        res[str(s)] = {k: math.sqrt(acc[k] / acc["nb" if k == "model_body" else "n"]) for k in ("model", "identity", "maisi", "model_body") if not (k == "maisi" and side is None)}
    return res


def main(path):
    cfg = yaml.safe_load(open(path)); ddp = "RANK" in os.environ
    if ddp: dist.init_process_group("nccl"); rank, world = dist.get_rank(), dist.get_world_size(); torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    else: rank, world = 0, 1
    dev = "cuda"; out = cfg["out_dir"]; os.makedirs(out, exist_ok=True); T = cfg.get("train", {}); torch.manual_seed(T.get("seed", 0) + rank)
    log = (lambda *m: print(time.strftime("%H:%M:%S"), f"[r{rank}]", *m, flush=True))
    D, side = build(cfg, dev); params = [p for p in D.parameters() if p.requires_grad]
    ema = copy.deepcopy(D.net).eval(); [p.requires_grad_(False) for p in ema.parameters()]
    opt = torch.optim.AdamW(params, lr=T.get("lr", 1e-4), weight_decay=T.get("weight_decay", 0.0), betas=(0.9, 0.99)); step = 0; ck = f"{out}/ckpt.pt"
    if os.path.exists(ck):
        s = torch.load(ck, map_location=dev); D.net.load_state_dict(s["net"]); ema.load_state_dict(s["ema"]); opt.load_state_dict(s["opt"]); step = s["step"]; log("resumed at step", step)
    net = torch.nn.parallel.DistributedDataParallel(D.net, device_ids=[torch.cuda.current_device()]) if ddp else D.net
    Dtrain = EDMDenoiser(net, sigma_data=D.sd, side=side)
    log("trainable params %.1fM" % (sum(p.numel() for p in params) / 1e6), "side", None if side is None else side.groups)
    d = cfg.get("data", {}); stream = CTRateStream(cfg.get("cache_dir", "/app/inputs"), rank, world, buffer=d.get("buffer", 48), uses=d.get("uses", 64), workers=d.get("workers", 8),
                                                   patch=d.get("patch", 128), limit=d.get("limit"), log=log)
    V = cfg.get("val", {}); val = None
    if rank == 0 and V.get("cases"):
        cases = V["cases"] if isinstance(V["cases"], list) else [l.strip() for l in open(V["cases"]) if l.strip()][: V.get("n_cases", 8)]
        val = fixed_val_patches(cases, local_root=V.get("local_root"), cache_dir=cfg.get("cache_dir", "/app/inputs"), patch=d.get("patch", 128), per_case=V.get("per_case", 2)); log("val patches", tuple(val.shape))
    De = EDMDenoiser(ema, sigma_data=D.sd, side=side); B = T.get("batch", 2); steps = T.get("steps", 10000); warm = T.get("warmup", 500); decay = T.get("ema", 0.999)
    stream.wait(T.get("min_buffer", 4)); t0 = time.time(); tl = 0.0; nl = 0
    while step < steps:
        x0 = stream.batch(B, dev); lr = T.get("lr", 1e-4) * min(1.0, (step + 1) / warm)
        for gr in opt.param_groups: gr["lr"] = lr
        with torch.autocast("cuda", dtype=torch.bfloat16): loss, _ = edm_loss(Dtrain, x0, P_mean=T.get("P_mean", -1.2), P_std=T.get("P_std", 1.2))
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(params, T.get("clip", 1.0)); opt.step(); step += 1; tl += loss.item(); nl += 1
        with torch.no_grad():
            for pe, p in zip(ema.parameters(), D.net.parameters()): pe.lerp_(p, 1 - decay)
        if rank == 0 and step % T.get("log_every", 50) == 0:
            r = dict(step=step, loss=tl / nl, lr=lr, s_per_step=(time.time() - t0) / nl, buffer=len(stream.fifo), **stream.stats); tl = 0.0; nl = 0; t0 = time.time()
            open(f"{out}/log.jsonl", "a").write(json.dumps(r) + "\n"); log(r)
        if rank == 0 and (step % T.get("ckpt_every", 1000) == 0 or step == steps):
            torch.save(dict(net=D.net.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(), step=step, cfg=cfg), ck + ".tmp"); os.replace(ck + ".tmp", ck)
        if rank == 0 and val is not None and (step % T.get("val_every", 1000) == 0 or step == steps):
            v = validate(De, side, val, V.get("sigmas_hu", [10, 25, 50, 100, 200, 400, 1000]), dev); open(f"{out}/val.jsonl", "a").write(json.dumps(dict(step=step, rmse_hu=v)) + "\n"); log("val", v)
    stream.close(); log("TRAIN DONE", step)
    if ddp: dist.destroy_process_group()


if __name__ == "__main__":
    main(sys.argv[1])

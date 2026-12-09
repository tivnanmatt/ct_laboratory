"""Phase 2 checks (GPU): python studies/generative_prior/test_learn.py [maisi_weights_dir]
1 zero-init side inputs leave the U-Net output unchanged   2 EDM is ~identity at small sigma   3 MAISI feature channels match
4 timing of one training step (plain / with MAISI) at batch 2, 128^3"""
import sys, time, copy, torch
from ct_laboratory.learn.unet3d import UNet3D
from ct_laboratory.learn.edm import EDMDenoiser, edm_loss
WD = sys.argv[1] if len(sys.argv) > 1 else "/app/inputs/maisi"; dev = "cuda"; torch.manual_seed(0)
x = torch.randn(1, 1, 128, 128, 128, device=dev) * 0.3; c = torch.zeros(1, device=dev)
a = UNet3D().to(dev); sc = {0: 129, 1: 256, 2: 712, 3: 256, 4: 512, 5: 512}; b = UNet3D(side_channels=sc).to(dev)
b.load_state_dict(a.state_dict(), strict=False)
side = {l: torch.randn(1, n, 128 >> l, 128 >> l, 128 >> l, device=dev) for l, n in sc.items()}
with torch.no_grad():                                                  # perturb all shared weights (incl. the zero-init output) so the check is not trivial
    for (n1, p1), (n2, p2) in zip(a.named_parameters(), [(n, p) for n, p in b.named_parameters() if not n.startswith("side_")]):
        assert n1 == n2; r = torch.randn_like(p1) * 0.01; p1.add_(r); p2.add_(r)
    ya, yb = a(x, c), b(x, c, side); print("1 zero-init side: max |diff|", (ya - yb).abs().max().item(), "| output scale", ya.abs().mean().item()); assert (ya - yb).abs().max() < 1e-5
    D = EDMDenoiser(a); s = torch.full((1,), 1e-4, device=dev); print("2 EDM at sigma 1e-4 (0.1 HU): max |D(x)-x| HU", ((D(x, s) - x).abs().max() * 1000).item())
from ct_laboratory.learn.maisi_features import MAISIFeatures, side_channels
mf = MAISIFeatures(WD, device=dev); f = mf(x.clamp(-1, 1).expand(2, -1, -1, -1, -1).contiguous(), torch.tensor([0.05, 0.2], device=dev))
got = {l: t.shape[1] for l, t in f.items()}; print("3 MAISI feature channels", got, "expected", side_channels(mf.groups)); assert got == side_channels(mf.groups)
for name, side_fn, net in (("plain", None, UNet3D()), ("maisi", mf, UNet3D(side_channels=side_channels(mf.groups)))):
    D = EDMDenoiser(net.to(dev), side=side_fn); opt = torch.optim.AdamW([p for p in D.parameters() if p.requires_grad], lr=1e-4); x0 = x.expand(2, -1, -1, -1, -1).contiguous()
    torch.cuda.reset_peak_memory_stats(); ts = []
    for i in range(6):
        torch.cuda.synchronize(); t0 = time.time()
        with torch.autocast("cuda", dtype=torch.bfloat16): loss, _ = edm_loss(D, x0)
        opt.zero_grad(); loss.backward(); opt.step(); torch.cuda.synchronize(); ts.append(time.time() - t0)
    print(f"4 {name}: params {sum(p.numel() for p in net.parameters()) / 1e6:.1f}M, s/step (batch 2) {sum(ts[2:]) / 4:.2f}, peak GB {torch.cuda.max_memory_allocated() / 1e9:.1f}")
print("ALL OK")

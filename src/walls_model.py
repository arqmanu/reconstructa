"""
Reconstructa - wall model: a small U-Net that marks, pixel by pixel, what is wall.

    train(...)          trains on the prepared CubiCasa5K crops, saving checkpoints to Google Drive
                        after every round, so training can be stopped and resumed.
    predict(...)        wall probability for a whole scanned plan (cut into overlapping tiles).
    rule_mask(...)      the rule used today by vectorize.py (keep strokes at least as thick as a wall),
                        to compare the model with the rules on the same plans.
    scores(...)         IoU, precision and recall of a wall mask against a hand-drawn one.

Command line (for later use from vectorize.py):
    python3 walls_model.py predict plan.png --weights best.pt --output plan_walls.png [--scale 1.0]
"""
import argparse, csv, json, math, os, time

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import walls_data as D

normalise = D.normalise


# ----------------------------------------------------------------- 1. the network
class Block(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                                 nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))

    def forward(self, x):
        return self.net(x)


class UNet(nn.Module):
    """Grey image in (1 channel), wall score out (1 channel, before the sigmoid).
    Image sides must be multiples of 2**depth (predict() uses 512 px tiles)."""
    def __init__(self, base=32, depth=4):
        super().__init__()
        ch = [base * 2 ** i for i in range(depth + 1)]
        self.depth = depth
        self.down = nn.ModuleList([Block(1, ch[0])] + [Block(ch[i], ch[i + 1]) for i in range(depth)])
        self.up = nn.ModuleList([nn.ConvTranspose2d(ch[i + 1], ch[i], 2, stride=2) for i in reversed(range(depth))])
        self.dec = nn.ModuleList([Block(2 * ch[i], ch[i]) for i in reversed(range(depth))])
        self.head = nn.Conv2d(ch[0], 1, 1)

    def forward(self, x):
        skips = []
        for i, blk in enumerate(self.down):
            x = blk(x if i == 0 else F.max_pool2d(x, 2))
            skips.append(x)
        x = skips.pop()
        for up, dec in zip(self.up, self.dec):
            x = dec(torch.cat([up(x), skips.pop()], 1))
        return self.head(x)


def to_input(gray):
    """uint8 grey image (white paper) -> float array, ink = high values. Same in training and use."""
    return 1.0 - gray.astype(np.float32) / 255.0


# ----------------------------------------------------------------- 2. training data
class Crops(torch.utils.data.Dataset):
    """Random aged crops from the prepared plans. With `seed`, the crops are always the same (validation)."""
    def __init__(self, folder, split, size=512, length=4000, seed=None, aged=True):
        self.folder, self.split, self.size, self.length, self.seed, self.aged = folder, split, size, length, seed, aged
        self.rows = D.read_index(folder, split)
        if not self.rows:
            raise SystemExit(f'No usable plans in {folder} for "{split}".')

    def __len__(self):
        return self.length

    def __getitem__(self, i):
        rng = np.random.default_rng(self.seed + i if self.seed is not None else torch.randint(0, 2 ** 31, (1,)).item())
        r = self.rows[int(rng.integers(len(self.rows)))]
        p = os.path.join(self.folder, self.split, r['key'])
        g = cv2.imread(p + '_img.png', cv2.IMREAD_GRAYSCALE)
        m = cv2.imread(p + '_mask.png', cv2.IMREAD_GRAYSCALE)
        x, y = D.crop(g, m, r['wall_px'], self.size, rng, aged=self.aged)
        return torch.from_numpy(to_input(x))[None], torch.from_numpy(y.astype(np.float32))[None]


def loss_fn(logits, y, pos_weight=3.0):
    """Cross-entropy (walls weigh more, they are a small part of the image) + Dice (overlap)."""
    bce = F.binary_cross_entropy_with_logits(logits, y, pos_weight=torch.tensor(pos_weight, device=y.device))
    p = torch.sigmoid(logits)
    inter = (p * y).sum((1, 2, 3)); tot = p.sum((1, 2, 3)) + y.sum((1, 2, 3))
    dice = 1 - ((2 * inter + 1) / (tot + 1)).mean()
    return bce + dice


def counts(prob, y, thr=0.5):
    pred = prob >= thr
    tp = (pred & (y > 0.5)).sum().item(); fp = (pred & (y <= 0.5)).sum().item(); fn = (~pred & (y > 0.5)).sum().item()
    return tp, fp, fn


def summary(tp, fp, fn):
    return dict(iou=tp / max(tp + fp + fn, 1), precision=tp / max(tp + fp, 1), recall=tp / max(tp + fn, 1))


# ----------------------------------------------------------------- 3. training
def train(data, out, epochs=20, steps=400, batch=8, size=512, lr=1e-3, val_crops=200, workers=2,
          fresh=False, log=print):
    """Train and save to `out` (a Google Drive folder):
       last.pt  everything needed to resume;  best.pt  the best model on the validation crops;
       history.csv  one line per round (epoch)."""
    os.makedirs(out, exist_ok=True)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    amp = dev == 'cuda'
    model = UNet().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    try:
        scaler = torch.amp.GradScaler('cuda', enabled=amp)
    except (AttributeError, TypeError):
        scaler = torch.cuda.amp.GradScaler(enabled=amp)
    start, best, hist = 0, -1.0, []
    last = os.path.join(out, 'last.pt')
    if os.path.exists(last) and not fresh:
        ck = torch.load(last, map_location=dev, weights_only=False)
        model.load_state_dict(ck['model']); opt.load_state_dict(ck['opt']); scaler.load_state_dict(ck['scaler'])
        start, best, hist = ck['epoch'], ck['best'], ck['history']
        log(f'Resuming after round {start} (best validation IoU so far {best:.3f}).')
    if start >= epochs:
        log(f'Already trained for {start} rounds. Raise ROUNDS to train more, or tick START_FRESH.')
        return model, hist
    tr = torch.utils.data.DataLoader(Crops(data, 'train', size, steps * batch), batch_size=batch, num_workers=workers,
                                     pin_memory=amp, drop_last=True, persistent_workers=workers > 0)
    va_set = Crops(data, 'val', size, val_crops, seed=12345)
    va = torch.utils.data.DataLoader(va_set, batch_size=batch, num_workers=workers)
    total = epochs * steps
    log(f'Training on {len(tr.dataset.rows)} plans, checking on {len(va_set.rows)} others · device: {dev}')
    for ep in range(start, epochs):
        model.train(); t0 = time.time(); run = 0.0
        for k, (x, y) in enumerate(tr):
            step = ep * steps + k
            for gp in opt.param_groups:                         # warm-up, then cosine decay
                gp['lr'] = lr * min(1.0, (step + 1) / 200) * 0.5 * (1 + math.cos(math.pi * step / total))
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            with torch.autocast(device_type='cuda' if amp else 'cpu', dtype=torch.float16 if amp else torch.bfloat16, enabled=amp):
                logits = model(x)
            loss = loss_fn(logits.float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            run += loss.item()
        model.eval(); c = np.zeros(3)
        with torch.no_grad():
            for x, y in va:
                x, y = x.to(dev), y.to(dev)
                with torch.autocast(device_type='cuda' if amp else 'cpu', dtype=torch.float16 if amp else torch.bfloat16, enabled=amp):
                    p = torch.sigmoid(model(x).float())
                c += counts(p, y)
        s = summary(*c)
        row = dict(round=ep + 1, loss=round(run / steps, 4), val_iou=round(s['iou'], 4), val_precision=round(s['precision'], 4),
                   val_recall=round(s['recall'], 4), minutes=round((time.time() - t0) / 60, 1))
        hist.append(row)
        improved = s['iou'] > best
        if improved:
            best = s['iou']
            torch.save(dict(model=model.state_dict(), round=ep + 1, val=s, size=size, wall_px=D.WALL_PX), os.path.join(out, 'best.pt'))
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), scaler=scaler.state_dict(), epoch=ep + 1, best=best,
                        history=hist), last + '.tmp')
        os.replace(last + '.tmp', last)                         # never leave a half-written checkpoint
        with open(os.path.join(out, 'history.csv'), 'w', newline='') as f:
            w = csv.DictWriter(f, list(row)); w.writeheader(); w.writerows(hist)
        log(f"Round {ep + 1}/{epochs} · loss {row['loss']:.3f} · validation IoU {row['val_iou']:.3f} "
            f"(precision {row['val_precision']:.2f}, recall {row['val_recall']:.2f}) · {row['minutes']} min"
            + (' · best so far, saved' if improved else ''))
    return model, hist


# ----------------------------------------------------------------- 4. using the model on a whole plan
def load(weights, device=None):
    dev = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    ck = torch.load(weights, map_location=dev, weights_only=False)
    m = UNet().to(dev); m.load_state_dict(ck['model']); m.eval()
    return m


@torch.no_grad()
def predict(model, gray, scale=1.0, tile=512, overlap=96, clean=True):
    """Wall probability (float 0..1) for a whole grey image, at the image's own size.
    `scale` resizes the plan first: the model knows walls 6-30 px thick."""
    dev = next(model.parameters()).device
    g = normalise(gray) if clean else gray
    H0, W0 = g.shape
    if scale != 1.0:
        g = cv2.resize(g, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    H, W = g.shape
    ph, pw = max(tile, H), max(tile, W)
    x = np.zeros((ph, pw), np.float32); x[:H, :W] = to_input(g)
    acc = np.zeros((ph, pw), np.float32); wsum = np.zeros((ph, pw), np.float32)
    win = np.outer(np.hanning(tile) + 0.05, np.hanning(tile) + 0.05).astype(np.float32)   # tiles blend smoothly
    step = tile - overlap
    ys = list(range(0, ph - tile + 1, step)); xs = list(range(0, pw - tile + 1, step))
    if ys[-1] != ph - tile: ys.append(ph - tile)
    if xs[-1] != pw - tile: xs.append(pw - tile)
    for y0 in ys:
        batch = [x[y0:y0 + tile, x0:x0 + tile] for x0 in xs]
        t = torch.from_numpy(np.stack(batch)[:, None]).to(dev)
        with torch.autocast(device_type='cuda' if dev.type == 'cuda' else 'cpu', enabled=dev.type == 'cuda'):
            p = torch.sigmoid(model(t).float()).cpu().numpy()[:, 0]
        for x0, pr in zip(xs, p):
            acc[y0:y0 + tile, x0:x0 + tile] += pr * win; wsum[y0:y0 + tile, x0:x0 + tile] += win
    prob = (acc / np.maximum(wsum, 1e-6))[:H, :W]
    if scale != 1.0:
        prob = cv2.resize(prob, (W0, H0), interpolation=cv2.INTER_LINEAR)
    return prob


# ----------------------------------------------------------------- 5. the rule used today (from vectorize.py)
def rule_mask(gray):
    """Walls as vectorize.py finds them today: measure the typical stroke thickness, keep only
    strokes at least a third of it thick, inside the building area. (Without its text removal
    and deskewing, so it can be compared pixel by pixel with a hand-drawn mask.)"""
    _, bw = cv2.threshold(normalise(gray), 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    dt = cv2.distanceTransform(bw, cv2.DIST_L2, 5)
    ridge = (dt > 0) & (dt == cv2.dilate(dt, np.ones((3, 3))))
    widths = np.bincount((2 * dt[ridge]).round().astype(int))
    cand = [(w * c, w) for w, c in enumerate(widths) if w >= 6]
    T = max(cand)[1] if cand else 6
    wall_min = int(np.clip(round(T / 3), 3, 7)); f = wall_min / 7
    min_length, big_area, keep_area = max(8, round(25 * f)), 3000 * f * f, 800 * f * f
    m = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (wall_min, wall_min)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    large = [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] > big_area]
    out = np.zeros_like(m)
    if not large:
        return out                                              # vectorize.py stops here: "No walls found"
    x0 = min(st[i, 0] for i in large); y0 = min(st[i, 1] for i in large)
    x1 = max(st[i, 0] + st[i, 2] for i in large); y1 = max(st[i, 1] + st[i, 3] for i in large)
    for i in range(1, n):
        x, y, w, h, a = st[i]
        inside = x >= x0 - 5 and y >= y0 - 5 and x + w <= x1 + 5 and y + h <= y1 + 5
        elongated = max(w, h) >= 3 * min(w, h) and max(w, h) >= min_length
        if inside and (a > keep_area or elongated):
            out[lab == i] = 255
    return out


# ----------------------------------------------------------------- 6. scores against a hand-drawn mask
def scores(pred, truth, tol=2):
    """IoU, precision and recall of a wall mask against a hand-drawn one.
    `tol` pixels of slack on the wall edges: hand tracing is not pixel-exact."""
    p, t = pred > 0, truth > 0
    k = np.ones((2 * tol + 1, 2 * tol + 1), np.uint8)
    t_wide = cv2.dilate(t.astype(np.uint8), k) > 0
    p_wide = cv2.dilate(p.astype(np.uint8), k) > 0
    precision = float((p & t_wide).sum() / max(p.sum(), 1))
    recall = float((t & p_wide).sum() / max(t.sum(), 1))
    iou = float((p & t).sum() / max((p | t).sum(), 1))
    return dict(iou=round(iou, 3), precision=round(precision, 3), recall=round(recall, 3))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('predict'); p.add_argument('image'); p.add_argument('--weights', required=True)
    p.add_argument('--output', required=True); p.add_argument('--scale', type=float, default=1.0)
    p.add_argument('--threshold', type=float, default=0.5)
    a = ap.parse_args()
    g = cv2.imread(a.image, cv2.IMREAD_GRAYSCALE)
    if g is None:
        raise SystemExit(f'Could not open {a.image}')
    prob = predict(load(a.weights), g, a.scale)
    cv2.imwrite(a.output, ((prob >= a.threshold) * 255).astype(np.uint8))
    print(json.dumps(dict(wall_share=round(float((prob >= a.threshold).mean()), 4))))


if __name__ == '__main__':
    main()

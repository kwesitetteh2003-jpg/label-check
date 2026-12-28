
"""Generate the three fictional Label Check sample photos.

All text is invented for this prototype. No real patient, pharmacy, clinic,
manufacturer or batch data is used. Output: samples/*.png (1600x1200).
"""
from __future__ import annotations

import math
import os
import random

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "samples")
F = "/usr/share/fonts/truetype/"
SANS = F + "liberation/LiberationSans-Regular.ttf"
SANS_B = F + "liberation/LiberationSans-Bold.ttf"
SANS_I = F + "liberation/LiberationSans-Italic.ttf"


def font(path, size):
    return ImageFont.truetype(path, size)


def noise(w, h, sigma, seed):
    rng = np.random.default_rng(seed)
    return rng.normal(0, sigma, (h, w))


def counter(w, h, base, seed):
    """Pharmacy counter: soft gradient, grain, faint vignette."""
    yy, xx = np.mgrid[0:h, 0:w]
    g = 1.0 + 0.10 * (xx / w) - 0.08 * (yy / h)
    img = np.zeros((h, w, 3), np.float32)
    for c in range(3):
        img[..., c] = base[c] * g
    img += noise(w, h, 3.0, seed)[..., None]
    # subtle wood-like streaks
    rng = np.random.default_rng(seed + 1)
    streaks = rng.normal(0, 1, (h, 1)) * 4
    streaks = np.repeat(streaks, w, axis=1)
    img += streaks[..., None]
    cx, cy = w / 2, h / 2
    r = np.sqrt(((xx - cx) / cx) ** 2 + ((yy - cy) / cy) ** 2)
    img *= (1 - 0.18 * np.clip(r - 0.4, 0, 1))[..., None]
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))


def paper_texture(img, sigma=2.5, seed=0):
    a = np.asarray(img).astype(np.float32)
    a += noise(a.shape[1], a.shape[0], sigma, seed)[..., None]
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def barcode(draw, x, y, w, h, seed, color=(25, 25, 25)):
    rng = random.Random(seed)
    cx = x
    while cx < x + w:
        bw = rng.choice([2, 2, 3, 4, 6])
        if rng.random() < 0.55:
            draw.rectangle([cx, y, cx + bw - 1, y + h], fill=color)
        cx += bw + rng.choice([2, 3])


def shadow_paste(bg, obj, pos, blur=28, offset=(18, 26), opacity=120):
    sh = Image.new("L", bg.size, 0)
    alpha = obj.split()[-1] if obj.mode == "RGBA" else Image.new("L", obj.size, 255)
    sh.paste(opacity, (pos[0] + offset[0], pos[1] + offset[1]), alpha)
    sh = sh.filter(ImageFilter.GaussianBlur(blur))
    dark = Image.new("RGB", bg.size, (20, 18, 16))
    bg = Image.composite(dark, bg, sh)
    bg.paste(obj, pos, obj if obj.mode == "RGBA" else None)
    return bg


def lighting(img, strength=0.10, angle=0.6):
    a = np.asarray(img).astype(np.float32)
    h, w = a.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    t = (xx / w) * math.cos(angle) + (yy / h) * math.sin(angle)
    t = (t - t.min()) / (t.max() - t.min())
    a *= (1 + strength * (t - 0.5) * 2)[..., None]
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def jpeg_roundtrip(img, q=88):
    import io
    b = io.BytesIO()
    img.save(b, "JPEG", quality=q)
    b.seek(0)
    return Image.open(b).convert("RGB")


# ---------------------------------------------------------------- sample 1
def sample_amoxicillin():
    W, H = 1180, 760
    box = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    face = Image.new("RGB", (W, H), (250, 249, 246))
    d = ImageDraw.Draw(face)
    teal = (15, 92, 104)
    # left brand band
    d.rectangle([0, 0, 70, H], fill=teal)
    d.rectangle([0, H - 120, W, H], fill=teal)
    d.rectangle([70, 0, W, 14], fill=(214, 92, 64))
    d.text((120, 70), "Amoxil-Sample", font=font(SANS_B, 118), fill=teal)
    d.text((124, 215), "Amoxicillin 500 mg Capsules", font=font(SANS, 66), fill=(35, 40, 44))
    d.line([124, 310, W - 90, 310], fill=(200, 200, 196), width=3)
    d.text((124, 345), "SAMPLE PRODUCT  ·  FICTIONAL LABEL", font=font(SANS_B, 30), fill=(170, 80, 60))
    d.text((124, 420), "20 Capsules", font=font(SANS_B, 46), fill=(35, 40, 44))
    d.text((124, 490), "Dosage: 1 capsule every 8 hours", font=font(SANS, 48), fill=(35, 40, 44))
    d.text((124, 560), "Oral use only. Keep out of reach of children.", font=font(SANS_I, 32), fill=(90, 92, 96))
    # right info panel
    px = 760
    d.rounded_rectangle([px, 340, W - 60, 640], radius=14, outline=(150, 155, 155), width=3)
    d.text((px + 26, 360), "EXP", font=font(SANS_B, 40), fill=(60, 64, 66))
    d.text((px + 130, 356), "08/2028", font=font(SANS_B, 50), fill=(20, 22, 24))
    d.text((px + 26, 440), "BATCH", font=font(SANS_B, 40), fill=(60, 64, 66))
    d.text((px + 170, 436), "AMX-204B", font=font(SANS_B, 50), fill=(20, 22, 24))
    barcode(d, px + 40, 545, 280, 48, seed=11)
    d.text((px + 40, 600), "6 000000 204011", font=font(SANS, 24), fill=(40, 40, 40))
    d.text((120, H - 88), "Label Check demo sample  ·  not a real medicine", font=font(SANS, 34), fill=(235, 240, 238))
    # capsule icon
    cx0 = px + 190
    d.rounded_rectangle([cx0, 100, cx0 + 190, 196], radius=48, fill=(214, 92, 64))
    d.rounded_rectangle([cx0 + 95, 100, cx0 + 190, 196], radius=48, fill=(236, 196, 92))
    d.rectangle([cx0 + 95, 100, cx0 + 120, 196], fill=(236, 196, 92))
    face = paper_texture(face, 2.2, 3)
    mask = Image.new("L", (W, H), 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, W - 1, H - 1], radius=18, fill=255)
    box.paste(face, (0, 0))
    box.putalpha(mask)
    box = box.rotate(-2.2, expand=True, resample=Image.BICUBIC)

    bg = counter(1600, 1200, (196, 186, 170), 5)
    scene = shadow_paste(bg, box, (190, 210), blur=34, offset=(22, 30), opacity=130)
    scene = lighting(scene, 0.08)
    return jpeg_roundtrip(scene, 90)


# ---------------------------------------------------------------- sample 2
def sample_metformin():
    W, H = 1600, 1200
    bg = counter(W, H, (150, 156, 160), 9)
    # amber bottle lying on its side, label facing camera
    bw, bh = 1240, 820
    bottle = Image.new("RGBA", (bw + 160, bh), (0, 0, 0, 0))
    body = Image.new("RGB", (bw, bh), (150, 78, 22))
    bd = ImageDraw.Draw(body)
    for x in range(bw):
        t = x / bw
        shade = 0.72 + 0.38 * math.sin(math.pi * min(1, t * 1.05))
        col = tuple(int(c * shade) for c in (168, 88, 26))
        bd.line([x, 0, x, bh], fill=col)
    # cap on the left
    cap = Image.new("RGB", (150, bh - 60), (232, 232, 228))
    cd = ImageDraw.Draw(cap)
    for x in range(0, 150, 9):
        cd.line([x, 0, x, bh - 60], fill=(205, 205, 200), width=3)
    bottle.paste(cap, (0, 30))
    bottle.paste(body, (140, 0))
    # white label
    lw, lh = 1060, 700
    lab = Image.new("RGB", (lw, lh), (252, 252, 250))
    ld = ImageDraw.Draw(lab)
    ld.rectangle([0, 0, lw, 26], fill=(15, 76, 92))
    ld.rectangle([0, lh - 26, lw, lh], fill=(15, 76, 92))
    ld.text((50, 60), "Metformin HCl 850 mg Tablets", font=font(SANS_B, 68), fill=(18, 22, 26))
    ld.text((50, 160), "Rx only  ·  60 tablets", font=font(SANS, 40), fill=(70, 74, 78))
    ld.line([50, 225, lw - 50, 225], fill=(190, 192, 192), width=3)
    ld.text((50, 255), "Directions:", font=font(SANS_B, 46), fill=(18, 22, 26))
    ld.text((300, 255), "1 tablet twice daily with meals", font=font(SANS, 46), fill=(18, 22, 26))
    ld.text((50, 350), "Expiry:", font=font(SANS_B, 50), fill=(18, 22, 26))
    ld.text((250, 348), "11/2027", font=font(SANS_B, 54), fill=(18, 22, 26))
    ld.text((520, 350), "Batch:", font=font(SANS_B, 50), fill=(18, 22, 26))
    ld.text((690, 348), "MTF-881K", font=font(SANS_B, 54), fill=(18, 22, 26))
    ld.text((50, 450), "FICTIONAL SAMPLE  ·  no patient data", font=font(SANS_B, 34), fill=(170, 80, 60))
    barcode(ld, 50, 530, 360, 110, seed=23)
    ld.text((50, 648), "0 00000 88103 7", font=font(SANS, 26), fill=(40, 40, 40))
    ld.text((520, 560), "Store below 30°C.", font=font(SANS_I, 32), fill=(80, 84, 88))
    ld.text((520, 610), "Keep out of reach of children.", font=font(SANS_I, 32), fill=(80, 84, 88))
    lab = paper_texture(lab, 2.0, 4)
    # slight cylindrical shading across label
    la = np.asarray(lab).astype(np.float32)
    xs = np.linspace(-1, 1, lw)
    la *= (1 - 0.10 * xs ** 2)[None, :, None]
    lab = Image.fromarray(np.clip(la, 0, 255).astype(np.uint8))
    bottle.paste(lab, (140 + 90, 60))
    bottle = bottle.rotate(1.6, expand=True, resample=Image.BICUBIC)
    # alpha from non-transparent
    scene = shadow_paste(bg, bottle, (70, 190), blur=36, offset=(20, 30), opacity=140)
    scene = lighting(scene, 0.07, 0.3)
    return jpeg_roundtrip(scene, 90)


# ---------------------------------------------------------------- sample 3
def sample_tricky():
    W, H = 1120, 740
    face = Image.new("RGB", (W, H), (246, 244, 236))
    d = ImageDraw.Draw(face)
    green = (28, 110, 70)
    d.rectangle([0, 0, W, 150], fill=green)
    d.text((60, 28), "Artemether-Lumefantrine", font=font(SANS_B, 84), fill=(255, 255, 255))
    d.text((62, 175), "20/120 mg Tablets", font=font(SANS_B, 64), fill=green)
    d.text((62, 270), "Antimalarial  ·  24 tablets", font=font(SANS, 42), fill=(50, 54, 56))
    d.text((62, 340), "SAMPLE PRODUCT  ·  FICTIONAL LABEL", font=font(SANS_B, 30), fill=(170, 80, 60))
    d.text((62, 420), "Dosage: 4 tablets twice daily for 3 days", font=font(SANS, 46), fill=(30, 34, 36))
    d.rounded_rectangle([62, 510, 640, 690], radius=14, outline=(150, 150, 146), width=3)
    d.text((88, 530), "EXP", font=font(SANS_B, 46), fill=(50, 54, 56))
    d.text((210, 526), "03/2027", font=font(SANS_B, 56), fill=(15, 17, 19))
    d.text((88, 610), "BATCH", font=font(SANS_B, 42), fill=(50, 54, 56))
    d.text((250, 606), "AL-317Q", font=font(SANS_B, 52), fill=(15, 17, 19))
    barcode(d, 740, 520, 310, 130, seed=31)
    face = paper_texture(face, 2.4, 8)

    # Blur ONLY the expiry value (not the EXP caption), then add a glare streak.
    ex0, ey0, ex1, ey1 = 200, 515, 470, 600
    region = face.crop((ex0, ey0, ex1, ey1)).filter(ImageFilter.GaussianBlur(11))
    face.paste(region, (ex0, ey0))

    box = face.convert("RGBA")
    mask = Image.new("L", (W, H), 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, W - 1, H - 1], radius=18, fill=255)
    box.putalpha(mask)
    box = box.rotate(1.4, expand=True, resample=Image.BICUBIC)

    bg = counter(1600, 1200, (92, 84, 76), 13)  # low light
    scene = shadow_paste(bg, box, (230, 220), blur=30, offset=(16, 22), opacity=150)

    # glare streak: bright diagonal band crossing the expiry area
    glare = Image.new("L", scene.size, 0)
    gd = ImageDraw.Draw(glare)
    gd.polygon([(560, 0), (760, 0), (1180, 1200), (900, 1200)], fill=150)
    gd.ellipse([520, 640, 980, 900], fill=120)
    glare = glare.filter(ImageFilter.GaussianBlur(60))
    white = Image.new("RGB", scene.size, (255, 252, 240))
    scene = Image.composite(white, scene, glare)

    # overall soft motion blur + low light
    scene = scene.transform(scene.size, Image.AFFINE, (1, 0.012, -6, 0, 1, 0), resample=Image.BICUBIC)
    scene = scene.filter(ImageFilter.GaussianBlur(2.2))
    a = np.asarray(scene).astype(np.float32) * 0.80
    a += noise(scene.size[0], scene.size[1], 5.0, 21)[..., None]
    scene = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    return jpeg_roundtrip(scene, 72)


def main():
    os.makedirs(OUT, exist_ok=True)
    sample_amoxicillin().save(os.path.join(OUT, "sample_amoxicillin_clear.png"))
    sample_metformin().save(os.path.join(OUT, "sample_metformin_clear.png"))
    sample_tricky().save(os.path.join(OUT, "sample_tricky_blurry.png"))
    print("wrote", OUT)


if __name__ == "__main__":
    main()

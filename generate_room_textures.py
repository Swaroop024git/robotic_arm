"""Generate procedural textures for the MuJoCo recreation of the user's room."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

OUT_DIR = Path(__file__).parent / "room_assets"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def make_floor_tiles(size: int = 512, tiles: int = 4) -> None:
    rng = np.random.default_rng(7)
    arr = np.zeros((size, size, 3), dtype=np.float32)
    tile_sz = size // tiles

    for ty in range(tiles):
        for tx in range(tiles):
            y0, y1 = ty * tile_sz, (ty + 1) * tile_sz
            x0, x1 = tx * tile_sz, (tx + 1) * tile_sz
            # Warm terracotta-brown mottled tile base
            base = np.array([145, 108, 86], dtype=np.float32) + rng.uniform(-16, 16, size=3)
            # Low-frequency cloudy noise for ceramic look
            small = rng.uniform(-26, 26, size=(8, 8))
            cloud = np.array(Image.fromarray(small).resize((tile_sz, tile_sz), Image.BICUBIC))
            fine = rng.normal(0, 5, size=(tile_sz, tile_sz))
            tile = np.clip(base[None, None, :] + (cloud + fine)[..., None], 40, 215)
            # Subtle warm/cool color variation inside each tile
            warm = np.array(
                Image.fromarray(rng.uniform(-10, 12, size=(6, 6))).resize(
                    (tile_sz, tile_sz), Image.BICUBIC
                )
            )
            tile[..., 0] = np.clip(tile[..., 0] + warm * 0.9, 40, 220)
            tile[..., 2] = np.clip(tile[..., 2] - warm * 0.6, 30, 200)
            # Grout border
            g = 3
            tile[:g, :] = [74, 56, 46]
            tile[-g:, :] = [74, 56, 46]
            tile[:, :g] = [74, 56, 46]
            tile[:, -g:] = [74, 56, 46]
            arr[y0:y1, x0:x1] = tile

    Image.fromarray(arr.astype(np.uint8)).save(OUT_DIR / "floor_tiles.png")


def make_wall_plaster(size: int = 256) -> None:
    rng = np.random.default_rng(13)
    coarse = np.array(
        Image.fromarray(rng.normal(0, 7, size=(32, 32))).resize((size, size), Image.BICUBIC)
    )
    fine = rng.normal(0, 3.5, size=(size, size))
    base = np.array([236, 233, 228], dtype=np.float32)
    arr = np.clip(base[None, None, :] + (coarse + fine)[..., None], 205, 250)
    Image.fromarray(arr.astype(np.uint8)).save(OUT_DIR / "wall_plaster.png")


def make_plaid_towel(size: int = 256) -> None:
    img = Image.new("RGB", (size, size), (45, 68, 112))
    draw = ImageDraw.Draw(img)
    step = 32
    for i in range(0, size, step):
        draw.rectangle([i, 0, i + 7, size], fill=(225, 228, 234))
        draw.rectangle([0, i, size, i + 7], fill=(225, 228, 234))
        draw.rectangle([i + 15, 0, i + 18, size], fill=(120, 145, 185))
        draw.rectangle([0, i + 15, size, i + 18], fill=(120, 145, 185))
    img.save(OUT_DIR / "plaid_towel.png")


def make_window_cloth(size: int = 256) -> None:
    img = Image.new("RGB", (size, size), (90, 92, 95))
    draw = ImageDraw.Draw(img)
    palette = [(48, 50, 54), (175, 102, 74), (195, 192, 186), (112, 115, 118), (62, 62, 66)]
    step = 64
    idx = 0
    for y in range(0, size, step):
        for x in range(0, size, step):
            c1 = palette[idx % len(palette)]
            c2 = palette[(idx + 2) % len(palette)]
            draw.polygon([(x, y), (x + step, y), (x, y + step)], fill=c1)
            draw.polygon([(x + step, y), (x + step, y + step), (x, y + step)], fill=c2)
            idx += 1
    img.save(OUT_DIR / "window_cloth.png")


def make_blanket(size: int = 256) -> None:
    rng = np.random.default_rng(21)
    stripes = np.array(
        Image.fromarray(rng.uniform(0, 1, size=(10, 20))).resize((size, size), Image.BICUBIC)
    )
    dark = np.array([78, 48, 34], dtype=np.float32)
    light = np.array([218, 194, 168], dtype=np.float32)
    mix = np.clip((stripes - 0.15) * 1.4, 0, 1)[..., None]
    arr = np.clip(dark * (1 - mix) + light * mix, 30, 240)
    Image.fromarray(arr.astype(np.uint8)).save(OUT_DIR / "blanket.png")


def make_wood_desk(size: int = 256) -> None:
    rng = np.random.default_rng(9)
    grain = np.array(
        Image.fromarray(rng.normal(0, 10, size=(6, 64))).resize((size, size), Image.BICUBIC)
    )
    base = np.array([196, 174, 142], dtype=np.float32)
    arr = np.clip(base[None, None, :] + grain[..., None], 140, 225)
    Image.fromarray(arr.astype(np.uint8)).save(OUT_DIR / "wood_desk.png")


def make_heater_grille(size: int = 256) -> None:
    img = Image.new("RGB", (size, size), (218, 214, 206))
    draw = ImageDraw.Draw(img)
    for y in range(6, size, 10):
        for x in range(6, size, 10):
            draw.rectangle([x, y, x + 5, y + 6], fill=(92, 86, 80))
    img.save(OUT_DIR / "heater_grille.png")


def main() -> None:
    make_floor_tiles()
    make_wall_plaster()
    make_plaid_towel()
    make_window_cloth()
    make_blanket()
    make_wood_desk()
    make_heater_grille()
    print(f"Generated textures in {OUT_DIR}")


if __name__ == "__main__":
    main()

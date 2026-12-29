#!/usr/bin/env python3
"""PC-side drawing and MNIST-style 28x28 INT8 image export for CNN V12.
No FPGA access; a separate Tcl script sends the exported image over JTAG.
"""
from __future__ import annotations
import argparse
from pathlib import Path
from PIL import Image, ImageDraw, ImageTk

SIDE = 280
TARGET_SIDE = 28
PIXEL_DIVISOR = 4  # Same as Stage16/Stage21 MNIST golden preprocessing.
OUTPUT = Path(__file__).resolve().parent / "output"


def prepare_mnist_like(src: Image.Image) -> Image.Image:
    """White-on-black ink to a 28x28 gray image: 20-pixel bbox + center of mass.

    This is an approximation of MNIST geometry, not a bit-exact reproduction of
    any dataset augmentation. The pixel *quantization* matches x//4.
    """
    src = src.convert("L")
    bbox_image = src.point(lambda v: 255 if v >= 12 else 0)
    bbox = bbox_image.getbbox()
    if bbox is None:
        raise ValueError("No ink detected: draw a digit first")
    cropped = src.crop(bbox)
    w, h = cropped.size
    # Keep content within 20x20; preserve aspect ratio.
    scale = 20.0 / max(w, h)
    nw = max(1, min(20, round(w * scale)))
    nh = max(1, min(20, round(h * scale)))
    resized = cropped.resize((nw, nh), Image.Resampling.LANCZOS)
    canvas = Image.new("L", (TARGET_SIDE, TARGET_SIDE), 0)
    canvas.paste(resized, ((28 - nw) // 2, (28 - nh) // 2))

    data = list(canvas.getdata())
    total = sum(data)
    if total <= 0:
        raise ValueError("Ink vanished after resizing")
    cx = sum((i % 28) * v for i, v in enumerate(data)) / total
    cy = sum((i // 28) * v for i, v in enumerate(data)) / total
    dx = round(13.5 - cx)
    dy = round(13.5 - cy)
    shifted = Image.new("L", (28, 28), 0)
    shifted.paste(canvas, (dx, dy))
    return shifted


def pixel_words(img: Image.Image) -> tuple[list[int], list[int]]:
    vals = [int(x) // PIXEL_DIVISOR for x in img.getdata()]
    if len(vals) != 784 or any(x < 0 or x > 63 for x in vals):
        raise ValueError("Unexpected image shape / quantization")
    words = [sum(vals[i + j] << (8 * j) for j in range(4)) for i in range(0, 784, 4)]
    return vals, words


def export_image(src: Image.Image, output_dir: Path) -> tuple[Path, Path]:
    img = prepare_mnist_like(src)
    vals, words = pixel_words(img)
    output_dir.mkdir(parents=True, exist_ok=True)
    preview = output_dir / "digit_28x28.png"
    mem = output_dir / "digit_28x28_int8.mem"
    img.save(preview)
    mem.write_text("\n".join(f"{word:08X}" for word in words) + "\n", encoding="ascii")
    # Read back the memory words to verify little-endian byte packing.
    recovered = []
    for word in words:
        recovered += [(word >> (8 * j)) & 0xFF for j in range(4)]
    assert recovered == vals
    assert len(mem.read_text(encoding="ascii").splitlines()) == 196
    return preview, mem


def self_test() -> None:
    img = Image.new("L", (280, 280), 0)
    d = ImageDraw.Draw(img)
    d.line([(68, 62), (218, 62), (125, 230)], fill=255, width=19, joint="curve")
    prepared = prepare_mnist_like(img)
    vals, words = pixel_words(prepared)
    assert len(vals) == 784 and len(words) == 196
    assert max(vals) > 0 and min(vals) == 0
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        preview, mem = export_image(img, Path(tmp))
        assert preview.is_file() and len(mem.read_text(encoding="ascii").splitlines()) == 196
    print("V12 PC DIGIT PREPROCESS/WORD PACKING SELF-TEST: PASS")


def gui() -> None:
    import tkinter as tk
    from tkinter import messagebox

    root = tk.Tk()
    root.title("CNN V12 — Draw a digit (PC → FPGA)")
    root.resizable(False, False)
    source = Image.new("L", (SIDE, SIDE), 0)
    drawer = ImageDraw.Draw(source)
    toolbar = tk.Frame(root, padx=10, pady=8)
    toolbar.pack()
    instr = tk.Label(root, text="Draw ONE white digit. Black background / white strokes, like MNIST.")
    instr.pack(pady=(0, 4))
    board = tk.Canvas(root, width=SIDE, height=SIDE, bg="black", highlightthickness=2, highlightbackground="gray")
    board.pack(padx=10, pady=5)
    last = [None]
    status = tk.StringVar(value="Ready. Draw a digit, then Export.")
    preview_label = tk.Label(root, bg="black", width=112, height=112)
    preview_label.pack(pady=5)
    tk.Label(root, text="28×28 preview (magnified)", font=("Arial", 9)).pack()

    def draw_pt(x: int, y: int) -> None:
        rad = 10
        drawer.ellipse((x - rad, y - rad, x + rad, y + rad), fill=255)
        board.create_oval(x - rad, y - rad, x + rad, y + rad, fill="white", outline="white")

    def on_down(e) -> None:
        last[0] = (e.x, e.y)
        draw_pt(e.x, e.y)

    def on_move(e) -> None:
        if last[0] is None:
            return
        x0, y0 = last[0]
        drawer.line((x0, y0, e.x, e.y), fill=255, width=20, joint="curve")
        board.create_line(x0, y0, e.x, e.y, fill="white", width=20, capstyle="round", joinstyle="round")
        draw_pt(e.x, e.y)
        last[0] = (e.x, e.y)

    def clear() -> None:
        nonlocal source, drawer
        board.delete("all")
        source = Image.new("L", (SIDE, SIDE), 0)
        drawer = ImageDraw.Draw(source)
        last[0] = None
        status.set("Cleared")

    def export() -> None:
        try:
            preview, mem = export_image(source, OUTPUT)
            img = Image.open(preview).resize((112, 112), Image.Resampling.NEAREST)
            photo = ImageTk.PhotoImage(img)
            preview_label.configure(image=photo)
            preview_label.image = photo
            status.set(f"EXPORTED: 196 words → {mem}")
        except Exception as exc:
            messagebox.showerror("Export failed", str(exc))

    board.bind("<Button-1>", on_down)
    board.bind("<B1-Motion>", on_move)
    board.bind("<ButtonRelease-1>", lambda _: last.__setitem__(0, None))
    tk.Button(toolbar, text="Clear", width=12, command=clear).pack(side="left", padx=4)
    tk.Button(toolbar, text="Export 28×28 + .mem", width=24, command=export).pack(side="left", padx=4)
    tk.Label(root, textvariable=status, wraplength=400, font=("Arial", 9), fg="#095b48").pack(pady=8, padx=8)
    root.mainloop()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args()
    if args.self_test:
        self_test()
    else:
        gui()

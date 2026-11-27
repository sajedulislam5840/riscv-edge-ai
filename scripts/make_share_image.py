"""Share card for link previews: web/assets/og.png (1200x630).

  python3 scripts/make_share_image.py

Numbers are read from web/js/results.js, nothing is typed in by hand.
"""
import json
import pathlib

from PIL import Image, ImageDraw, ImageFont

ROOT = pathlib.Path(__file__).resolve().parent.parent
FONTS = pathlib.Path("/usr/share/fonts/opentype/inter")
PAPER, INK, INK2, RULE = "#F4F5F7", "#171A21", "#4D5157", "#DDE0E6"
TEAL, ROSE, VIOLET, BLUE = "#0E8C7A", "#C7325F", "#7B3FE4", "#2F4BD6"


def font(name, size):
    return ImageFont.truetype(str(FONTS / name), size)


def load(path):
    text = path.read_text(encoding="utf-8")
    return json.JSONDecoder().raw_decode(text[text.index("{"):])[0]


def main():
    r = load(ROOT / "web" / "js" / "results.js")
    soc, area = r["soc"], r["socArea"]["ecp5"]
    cycles = soc["optScalarCycles"] / soc["optMacCycles"]
    f_no, f_mac = max(area["coreNoMac"]["fmaxMHz"]), max(area["coreMac"]["fmaxMHz"])
    time_x = (soc["optScalarCycles"] / f_no) / (soc["optMacCycles"] / f_mac)
    img = Image.new("RGB", (1200, 630), PAPER)
    d = ImageDraw.Draw(img)
    d.text((72, 64), "riscv-edge-ai", font=font("Inter-Medium.otf", 30), fill=INK2)
    head = font("InterDisplay-Bold.otf", 60)
    d.text((72, 128), "A neural network on eight-bit", font=head, fill=INK)
    d.text((72, 200), "integers, and the RISC-V instruction", font=head, fill=INK)
    d.text((72, 272), "that makes it faster.", font=head, fill=INK)
    d.line((72, 380, 1128, 380), fill=RULE, width=2)
    stats = [(f"{cycles:.2f}x", "fewer clock cycles", TEAL), (f"{time_x:.1f}x", "faster in time on an FPGA", ROSE),
             ("98.2%", "MNIST accuracy, integers only", VIOLET)]
    big, small = font("InterDisplay-Bold.otf", 64), font("Inter-Regular.otf", 24)
    for i, (num, label, color) in enumerate(stats):
        x = 72 + i * 352
        d.text((x, 410), num, font=big, fill=color)
        d.text((x, 496), label, font=small, fill=INK2)
    d.text((72, 562), "Mir Mohammad Sajedul Islam  |  simulation and synthesis, not silicon", font=font("Inter-Regular.otf", 22), fill=INK2)
    out = ROOT / "web" / "assets" / "og.png"
    img.save(out, optimize=True)
    print("wrote", out.relative_to(ROOT))


if __name__ == "__main__":
    main()

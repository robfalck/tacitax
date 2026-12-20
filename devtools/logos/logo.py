import argparse
import sys
from pathlib import Path

# The lettering is drawn as outlines, so it looks the same without the font installed.
FONT = Path(sys.prefix) / "fonts" / "Inter-SemiBold.otf"
FONT_SIZE = 250
LETTER_SPACING = -6
BASELINE = 390
TEXT_LEFT = 427  # tucks the "a" under the scroll

# The edges of the column, and the space around the full logo.
LEFT, TOP, BOTTOM = 71, 108, 410
MARGIN = 40

FILLS = {
    "none": "none",
    "white": "#FFFFFF",
    "off-white": "#F1F5F9",
    "navy": "#000080",
    "muted-navy": "#3A4F7A",  # close to the hue of midnight-navy
    "midnight-navy": "#0B1324",  # the outline, and the dark version's background
}

COLUMN_T_GROUP = """
  <g fill="{fill}"
     stroke="{stroke}"
     stroke-width="{stroke_width}"
     stroke-linejoin="round"
     stroke-linecap="round">

    <!-- Top Abacus Bar -->
    <rect x="112" y="108" width="288" height="22" rx="4"/>

    <!-- Capital Bridge with Ionic Volute Scrolls -->
    <path d="M 118 142
             H 394
             C 422.74 142, 444.81 167.32, 440.25 195.47
             C 436 221.76, 410.45 238.42, 386.72 232.51
             C 365.81 227.3, 356.02 206.93, 363.68 190.63
             C 370.62 175.88, 388.47 171.69, 399.59 179.69
             C 408.85 186.36, 409.16 198.43, 402.04 203.83
             C 396.22 208.25, 388.39 205.97, 386 200
             C 389.1 200.9, 392.51 199.34, 393.77 196.3
             C 395.42 192.31, 392.5 187.83, 387.76 187.74
             C 380.89 187.6, 375.25 196.77, 379.95 205.99
             C 385.67 217.2, 402.47 220.34, 414.04 210.11
             C 425.82 199.7, 426.58 180.39, 413.45 168.12
             C 406.06 161.22, 395.87 158, 386 158
             H 126
             C 116.13 158, 105.94 161.22, 98.55 168.12
             C 85.42 180.39, 86.18 199.7, 97.96 210.11
             C 109.53 220.34, 126.33 217.2, 132.05 205.99
             C 136.75 196.77, 131.11 187.6, 124.24 187.74
             C 119.5 187.83, 116.58 192.31, 118.23 196.3
             C 119.49 199.34, 122.9 200.9, 126 200
             C 123.61 205.97, 115.78 208.25, 109.96 203.83
             C 102.84 198.43, 103.15 186.36, 112.41 179.69
             C 123.53 171.69, 141.38 175.88, 148.32 190.63
             C 155.98 206.93, 146.19 227.3, 125.28 232.51
             C 101.55 238.42, 76 221.76, 71.75 195.47
             C 67.19 167.32, 89.26 142, 118 142 Z"/>

    <!-- Necking / Echinus Support -->
    <rect x="178" y="170" width="156" height="22" rx="4"/>

    <!-- Column Shaft, with the flutes cut out -->
    <path fill-rule="evenodd"
          d="M 196 204 H 316 V {shaft_bottom} H 196 Z
             M 216 223 A 5 5 0 0 1 226 223 V 371 A 5 5 0 0 1 216 371 Z
             M 240 223 A 5 5 0 0 1 250 223 V 371 A 5 5 0 0 1 240 371 Z
             M 262 223 A 5 5 0 0 1 272 223 V 371 A 5 5 0 0 1 262 371 Z
             M 286 223 A 5 5 0 0 1 296 223 V 371 A 5 5 0 0 1 286 371 Z"/>

    <!-- Column Base -->
    <path d="M 182 390 H 330 C 338 390, 342 396, 342 404 V 410
             H 170 V 404 C 170 396, 174 390, 182 390 Z"/>
  </g>
"""

WORDMARK_BLOCK = """
  <path fill="{fill}"
        stroke="{stroke}"
        stroke-width="{stroke_width}"
        stroke-linejoin="round"
        d="{outline}"/>
"""

BACKGROUND = '<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{corner}" fill="{bg}"/>'

SVG_TEMPLATE = """<svg xmlns="http://www.w3.org/2000/svg"
     viewBox="{vb_x} {vb_y} {vb_w} {vb_h}" width="{out_w}" height="{out_h}"
     role="img" aria-label="Tacitax Logo">
  <title>Tacitax Logo</title>
  {background}
{column}
{wordmark}
</svg>
"""


def outline_text(text):
    """Return SVG path data for the text, and its right edge."""
    try:
        from fontTools.pens.boundsPen import BoundsPen
        from fontTools.pens.svgPathPen import SVGPathPen
        from fontTools.pens.transformPen import TransformPen
        from fontTools.ttLib import TTFont
    except ImportError as exc:
        raise SystemExit("--full requires 'fonttools' (it is in pixi's dev environment)") from exc
    if not FONT.exists():
        raise SystemExit(f"--full requires {FONT} (it is in pixi's dev environment)")

    font = TTFont(FONT)
    glyphs, names = font.getGlyphSet(), font.getBestCmap()
    scale = FONT_SIZE / font["head"].unitsPerEm
    path = SVGPathPen(glyphs, ntos=lambda value: f"{value:.2f}".rstrip("0").rstrip("."))
    bounds = BoundsPen(glyphs)
    x = None
    for char in text:
        glyph = glyphs[names[ord(char)]]
        if x is None:  # place the first letter by its ink, not its origin
            first = BoundsPen(glyphs)
            glyph.draw(first)
            x = TEXT_LEFT - scale * first.bounds[0]
        for pen in (path, bounds):
            glyph.draw(TransformPen(pen, (scale, 0, 0, -scale, x, BASELINE)))
        x += scale * glyph.width + LETTER_SPACING
    return path.getCommands(), bounds.bounds[2]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate the minimalist Tacitax logo as SVG or PNG."
    )
    parser.add_argument(
        "output",
        type=Path,
        help="Output file path. Defaults to .svg if no suffix is given; .png is also supported.",
    )
    parser.add_argument(
        "--size",
        type=int,
        default=512,
        help="Output height in pixels (width scales proportionally for --full; default: 512).",
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="Generate the full 'Tacitax' wordmark lockup.",
    )
    parser.add_argument(
        "--light",
        action="store_true",
        help="Generate the version for light pages, on white (default: for dark pages).",
    )
    parser.add_argument(
        "--transparent",
        action="store_true",
        help="Leave out the background.",
    )
    parser.add_argument(
        "--fill",
        choices=FILLS,
        help="Color of the column and letters (default: muted-navy with --light, else off-white). "
        "With --light, the pale colors and none get an outline.",
    )
    args = parser.parse_args()

    if args.size <= 0:
        parser.error("--size must be a positive integer")
    if args.fill is None:
        args.fill = "muted-navy" if args.light else "off-white"
    if args.fill == "none" and not args.light:
        parser.error("--fill none needs --light, because the dark version has no outline")

    out_path = args.output
    suffix = out_path.suffix.lower()
    if suffix == "":
        out_path = out_path.with_suffix(".svg")
        suffix = ".svg"
    elif suffix not in {".svg", ".png"}:
        parser.error(f"Unsupported output suffix '{suffix}'. Use .svg, .png, or omit the suffix.")

    fill = FILLS[args.fill]
    bg = "#FFFFFF" if args.light else FILLS["midnight-navy"]
    # Pale colors need an outline to show up on a light page.
    outlined = args.light and args.fill in {"none", "white", "off-white"}
    stroke, stroke_width = (FILLS["midnight-navy"], 4) if outlined else ("none", 0)

    if args.full:
        outline, right = outline_text("acitax")
        vb_x, vb_y = LEFT - MARGIN, TOP - MARGIN
        vb_w, vb_h = round(right + MARGIN - vb_x), BOTTOM + MARGIN - vb_y
        corner = 0
        wordmark = WORDMARK_BLOCK.format(
            outline=outline,
            fill=fill,
            stroke=stroke,
            stroke_width=stroke_width,
        )
        out_h = args.size
        out_w = round(args.size * (vb_w / vb_h))
    else:
        vb_x, vb_y, vb_w, vb_h = 0, 0, 512, 512
        corner = 96
        wordmark = ""
        out_w = out_h = args.size

    background = "<!-- No background -->"
    if not args.transparent:
        background = BACKGROUND.format(x=vb_x, y=vb_y, w=vb_w, h=vb_h, corner=corner, bg=bg)

    column = COLUMN_T_GROUP.format(
        # Without an outline, overlap the base so that no gap shows between them.
        shaft_bottom=390 if outlined else 394,
        fill=fill,
        stroke=stroke,
        stroke_width=stroke_width,
    )

    svg_content = (
        SVG_TEMPLATE.format(
            vb_x=vb_x,
            vb_y=vb_y,
            vb_w=vb_w,
            vb_h=vb_h,
            out_w=out_w,
            out_h=out_h,
            background=background,
            column=column.rstrip(),
            wordmark=wordmark.rstrip(),
        ).strip()
        + "\n"
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)

    if suffix == ".svg":
        out_path.write_text(svg_content, encoding="utf-8", newline="\n")
    else:
        try:
            import cairosvg
        except ImportError as exc:
            raise SystemExit(
                "PNG export requires 'cairosvg' (install with: pip install cairosvg)"
            ) from exc
        cairosvg.svg2png(
            bytestring=svg_content.encode("utf-8"),
            write_to=str(out_path),
            output_width=out_w,
            output_height=out_h,
        )

    print(f"Wrote {out_path.resolve()} ({out_w}x{out_h})")


if __name__ == "__main__":
    main()

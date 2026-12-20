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

COLUMN_T_GROUP = """
  <g fill="{col_fill}"
     stroke="{col_stroke}"
     stroke-width="{col_sw}"
     stroke-linejoin="round"
     stroke-linecap="round">

    <!-- Top Abacus Bar -->
    <rect x="112" y="108" width="288" height="22" rx="4"/>

    <!-- Capital Bridge with Ionic Volute Scrolls -->
    <path d="M 118 142
             H 394
             C 424 142, 444 166, 440 196
             C 436 222, 412 238, 386 232
             C 366 228, 356 208, 364 190
             C 370 176, 388 172, 400 180
             C 408 186, 410 198, 402 204
             C 396 208, 388 206, 386 200
             C 388 200, 392 200, 394 196
             C 396 192, 392 188, 388 188
             C 380 188, 376 196, 380 206
             C 386 218, 402 220, 414 210
             C 426 200, 426 180, 414 168
             C 406 160, 396 158, 386 158
             H 126
             C 116 158, 106 160, 98 168
             C 86 180, 86 200, 98 210
             C 110 220, 126 218, 132 206
             C 136 196, 132 188, 124 188
             C 120 188, 116 192, 118 196
             C 120 200, 124 200, 126 200
             C 124 206, 116 208, 110 204
             C 102 198, 104 186, 112 180
             C 124 172, 142 176, 148 190
             C 156 208, 146 228, 126 232
             C 100 238, 76 222, 72 196
             C 68 166, 88 142, 118 142 Z"/>

    <!-- Necking / Echinus Support -->
    <rect x="178" y="170" width="156" height="22" rx="4"/>

    <!-- Column Shaft, with the flutes cut out -->
    <path fill-rule="evenodd"
          d="M 196 204 H 316 V 390 H 196 Z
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
  <path fill="{text_fill}"
        stroke="{text_stroke}"
        stroke-width="{text_sw}"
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
        help="Generate the light-mode thin black outline version on white (default: dark mode).",
    )
    parser.add_argument(
        "--transparent",
        action="store_true",
        help="Leave out the background. Use the default on dark pages, and --light on light ones.",
    )
    args = parser.parse_args()

    if args.size <= 0:
        parser.error("--size must be a positive integer")

    out_path = args.output
    suffix = out_path.suffix.lower()
    if suffix == "":
        out_path = out_path.with_suffix(".svg")
        suffix = ".svg"
    elif suffix not in {".svg", ".png"}:
        parser.error(f"Unsupported output suffix '{suffix}'. Use .svg, .png, or omit the suffix.")

    if args.light:
        bg = "#FFFFFF"
        col_fill = "#FFFFFF"
        col_stroke = "#0B1324"
        col_sw = "4"
        text_fill = "none"
        text_stroke = "#0B1324"
        text_sw = "4"
    else:
        bg = "#0B1324"
        col_fill = "#F1F5F9"
        col_stroke = "none"
        col_sw = "0"
        text_fill = "#F1F5F9"
        text_stroke = "none"
        text_sw = "0"

    if args.transparent and args.light:
        col_fill = "none"

    if args.full:
        outline, right = outline_text("acitax")
        vb_x, vb_y = LEFT - MARGIN, TOP - MARGIN
        vb_w, vb_h = round(right + MARGIN - vb_x), BOTTOM + MARGIN - vb_y
        corner = 0
        wordmark = WORDMARK_BLOCK.format(
            outline=outline,
            text_fill=text_fill,
            text_stroke=text_stroke,
            text_sw=text_sw,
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
        col_fill=col_fill,
        col_stroke=col_stroke,
        col_sw=col_sw,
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
        out_path.write_text(svg_content, encoding="utf-8")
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

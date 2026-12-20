# tacitax logos

| File | Logo | Use on |
|---|---|---|
| `tacitax_logo.png` | Column only | Light pages |
| `tacitax_logo_dark.png` | Column only | Dark pages |
| `tacitax_logo_full.png` | Full name | Light pages |
| `tacitax_logo_full_dark.png` | Full name | Dark pages |

All four have transparent backgrounds.

## Generating them

Don't edit the files by hand. Change [`logo.py`](logo.py), then run these from the root of the
repository. They need [pixi](https://pixi.sh), which installs everything else, including the font.

```
pixi run logo devtools/logos/tacitax_logo.png --light --transparent
pixi run logo devtools/logos/tacitax_logo_dark.png --transparent
pixi run logo devtools/logos/tacitax_logo_full.png --full --light --transparent
pixi run logo devtools/logos/tacitax_logo_full_dark.png --full --transparent
```

For other colors and sizes, see `pixi run logo --help`. Use a name ending in `.svg` for an SVG. These
are PNGs because Chrome can draw the curves of an SVG with rough edges.

The lettering is [Inter](https://rsms.me/inter/) SemiBold.

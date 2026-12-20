# tacitax logos

| File | Logo | Use on |
|---|---|---|
| `tacitax_logo.svg` | Column only | Light pages |
| `tacitax_logo_dark.svg` | Column only | Dark pages |
| `tacitax_logo_full.svg` | Full name | Light pages |
| `tacitax_logo_full_dark.svg` | Full name | Dark pages |

All four have transparent backgrounds.

## Generating them

Don't edit the files by hand. Change [`logo.py`](../logo.py), then run these from the root of the
repository. They need [pixi](https://pixi.sh), which installs everything else, including the font.

```
pixi run logo devtools/logos/tacitax_logo.svg --transparent --fill muted-navy
pixi run logo devtools/logos/tacitax_logo_dark.svg --transparent
pixi run logo devtools/logos/tacitax_logo_full.svg --full --transparent --fill muted-navy
pixi run logo devtools/logos/tacitax_logo_full_dark.svg --full --transparent
```

For other colors and sizes, an outlined version (`--light`) or PNG files, see
`pixi run logo --help`.

The lettering is [Inter](https://rsms.me/inter/) SemiBold, drawn as outlines, so the logos look the
same without the font installed.

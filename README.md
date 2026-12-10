# Lakeside Seasons

Three self-contained, procedural 24-bit TrueColor terminal animations rendered with NumPy. The lakeside editions feature shimmering reflections and cycle through **Summer -> Autumn -> Winter -> Spring**:

- `lakeside.py`: A lakeside weeping willow with a hanging wooden rope swing.
- `lakeside_pine.py`: An evergreen pine, an animated meadow bunny, and a rabbit hole. Spring and Summer add meadow flowers, mushrooms, and stones. Toggle between day and night to see daytime birds, night stars and shooting stars, moonlit lake reflections, and a Winter aurora. In Winter, the pine becomes a decorated Christmas tree with lights, a star, and gifts while the bunny retreats into its burrow.
- `miata.py`: A front-facing NA Miata cruising a perspective road, with an automatic day/night cycle, pop-up headlights, occupants, and smoothly changing seasonal roadside scenery.

## Setup

```bash
pip install -r requirements.txt
python lakeside.py        # Weeping willow lakeside edition
python lakeside_pine.py   # Evergreen pine & Winter Christmas tree edition
python miata.py           # Full-screen NA Miata road trip
```

## Terminal Recommendations

- **TrueColor Terminal**: Use Windows Terminal (`wt`), VS Code Integrated Terminal, iTerm2, Kitty, Alacritty, or GNOME Terminal.
- **Render Modes**:
  - `block` (default): Uses Unicode half-blocks (`▀`) to render **2x vertical square pixels** with full background + foreground TrueColor — crisp and unmistakable even at default font size.
  - `typo` (`--style typo` or press `M`): Renders a tinted typographic character grid (` ·.:-=+*#%@`) with colored cell backgrounds. Zoom out (`Ctrl + -`) for finer resolution.

## Interactive Controls

| Key | Action |
| --- | --- |
| `1` | Smoothly transition to & lock **Summer** (sunbeams, greenery, fireflies) |
| `2` | Smoothly transition to & lock **Autumn** (warm colors, falling leaves) |
| `3` | Smoothly transition to & lock **Winter** (snow and winter scenery; the pine edition adds Christmas lights and gifts) |
| `4` | Smoothly transition to & lock **Spring** (fresh colors and floating petals) |
| `M` | Toggle render style live (`block` square pixels vs `typo` character grid) |
| `C` | Toggle automatic seasonal cycle on/off |
| `N` | Smoothly toggle between **Day** and **Night**, locking the time |
| `D` | Toggle the automatic day/night cycle on/off |
| `H` | Toggle the Miata's pop-up headlights manually |
| `Space` | Pause / resume animation |
| `Q` / `Esc` / `Ctrl+C` | Quit and restore terminal state |

## CLI Options

```text
python lakeside.py --style block --fps 35 --cycle-seconds 52
python lakeside_pine.py --style typo --ascii
python lakeside_pine.py --season winter
python lakeside_pine.py --time night --day-seconds 28
python lakeside.py --width 140 --height 42
python lakeside_pine.py --headless-test 120
python miata.py --style block --fps 35
python miata.py --style typo --ascii --time night
python miata.py --headless-test 120 --width 120 --height 36
```

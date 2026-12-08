# Lakeside Seasons (`lakeside.py`)

A self-contained, pure-procedural 24-bit TrueColor terminal animation rendered with NumPy. Watch a lakeside weeping willow tree, hanging wooden rope swing, and shimmering lake reflections morph continuously through **Summer -> Autumn -> Winter -> Spring**.

## Setup

```bash
pip install -r requirements.txt
python lakeside.py
```

## Terminal Recommendations

- **TrueColor Terminal**: Use Windows Terminal (`wt`), VS Code Integrated Terminal, iTerm2, Kitty, Alacritty, or GNOME Terminal.
- **Render Modes**:
  - `block` (default): Uses Unicode half-blocks (`▀`) to render **2x vertical square pixels** with full background + foreground TrueColor — crisp and unmistakable even at default font size.
  - `typo` (`--style typo` or press `M`): Renders a tinted typographic character grid (` ·.:-=+*#%@`) with colored cell backgrounds. Zoom out (`Ctrl + -`) for finer resolution.

## Interactive Controls

| Key | Action |
| --- | --- |
| `1` | Smoothly transition to & lock **Summer** (sunbeams, lush canopy, fireflies) |
| `2` | Smoothly transition to & lock **Autumn** (amber/crimson canopy, falling leaves) |
| `3` | Smoothly transition to & lock **Winter** (bare frosted branches, snowbank, 2-layer snow) |
| `4` | Smoothly transition to & lock **Spring** (pastel greens, pink blossoms, floating petals) |
| `M` | Toggle render style live (`block` square pixels vs `typo` character grid) |
| `C` | Toggle automatic seasonal cycle on/off |
| `Space` | Pause / resume animation |
| `Q` / `Esc` / `Ctrl+C` | Quit and restore terminal state |

## CLI Options

```text
python lakeside.py --style block --fps 35 --cycle-seconds 52
python lakeside.py --style typo --ascii
python lakeside.py --season winter
python lakeside.py --width 140 --height 42
python lakeside.py --headless-test 120
```

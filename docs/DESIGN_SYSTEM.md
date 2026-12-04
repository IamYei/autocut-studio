# AutoCut Studio Design System

## 1. Visual Identity & Aesthetic Direction

- **Subject**: Broadcast-precision K-pop stage & live-show cutting workstation.
- **Aesthetic**: **Obsidian Stage Studio** — young, high-craft, energetic dark-first workspace combining Apple Pro App calm precision, TMPGEnc's four-stage operational clarity, and subtle stage-lighting coral & broadcast-amber accents.
- **Signature Element**: The **Unified Stage-Ribbon Timeline**, aligning Audio Waveform, Thumbnail Filmstrip, Color-coded Segment/Chapter Ribbons, AI Evidence Markers, and Live Smart-Render Analysis on a single zero-based frame axis.

## 2. Semantic Color Tokens

### Studio Obsidian (Dark Default)
| Token | Hex | Role |
| --- | --- | --- |
| `BgCanvas` | `#0B0D12` | Primary application canvas |
| `BgSurface` | `#121620` | Panels, sidebars, inspector cards |
| `BgElevated` | `#1A202E` | Raised cards, toolbar pills, active inputs |
| `BgHover` | `#232B3D` | Interactive hover surface |
| `BorderSubtle` | `#242C3D` | 1px hairline structural dividers |
| `BorderStrong` | `#354159` | Focused inputs, active card outlines |
| `AccentPrimary` | `#FF4D6D` | Stage spotlight coral — primary CTA, active stage pill |
| `AccentPrimaryHover` | `#FF6B85` | Primary hover |
| `AccentSecondary` | `#FFB020` | Broadcast amber — playhead, review-needed indicator |
| `AccentCyan` | `#38BDF8` | Technical info, re-encode range, OCR crops |
| `AccentEmerald` | `#22C55E` | Verified export, smart-copy range, confirmed segment |
| `AccentViolet` | `#A78BFA` | Chapters, audio references, VCR links |
| `AccentDanger` | `#F43F5E` | Failed jobs, destructive actions, ad/discard range |
| `TextPrimary` | `#F4F6FA` | Primary ink (contrast > 15:1) |
| `TextSecondary` | `#9CA7BC` | Secondary labels (contrast > 6.5:1) |
| `TextMuted` | `#69758C` | Captions, inactive hints |

### Studio Porcelain (Optional Light Mode)
| Token | Hex | Role |
| --- | --- | --- |
| `BgCanvas` | `#F5F7FB` | Light canvas |
| `BgSurface` | `#FFFFFF` | Cards and sidebars |
| `BgElevated` | `#EDF1F8` | Toolbar pills and inputs |
| `BorderSubtle` | `#DCE3EE` | Hairline borders |
| `AccentPrimary` | `#E11D48` | High-contrast coral-rose (WCAG AA+) |
| `TextPrimary` | `#0F172A` | Primary ink |
| `TextSecondary` | `#475569` | Secondary labels |

## 3. Typography & CJK/Hangul Discipline
- **UI Sans**: `Inter`, with OS native CJK/Hangul fallback (`PingFang SC`, `Apple SD Gothic Neo`, `Hiragino Sans`, `Microsoft YaHei UI`, `Malgun Gothic`, `Noto Sans CJK`).
- **Tabular Monospace**: `JetBrains Mono` / `SF Mono` / `Consolas` for all timecodes (`00:00:00.000`), frame counters, PTS, bitrates, and progress metrics to prevent horizontal jitter during playback/scrubbing.
- **Scale**: Display `20px / 700`, Section `14px / 600`, Body `13px / 400`, Compact Label `11.5px / 500`, Mono Data `12px / 500`.

## 4. Iconography & Accessibility Rules
- **Zero emojis as UI icons** — all icons are crisp 1.5–1.75px stroke SVG/Avalonia `StreamGeometry` vector paths.
- **Never color-only** — every segment kind, review state, render mode, and export status combines color + icon/glyph + concise localized label.
- **Immediate tactile response** — hover and active state transitions tuned to `120–200ms` cubic easing without layout shift; keyboard focus rings preserved; shortcuts suppressed when text inputs hold focus.
- **Multi-language width resilience** — tested across `zh-CN`, `en-US`, `ko-KR`, `ja-JP` with ellipsis + full tooltips on tight cells.

## 5. Keyboard Shortcuts (LosslessCut + TMPGEnc Inspired)
| Key | Action |
| --- | --- |
| `Space` | Play / Pause |
| `←` / `→` | Step −1 / +1 exact source frame |
| `Shift + ←` / `Shift + →` | Jump −1s / +1s |
| `I` / `O` | Set segment In / Out point at playhead |
| `S` | Split segment at playhead |
| `M` | Merge selected segment with next |
| `C` | Create chapter at current range |
| `L` | Toggle loop playback on selected segment |
| `[` / `]` | Jump to Previous / Next Needs-Review segment |
| `Ctrl/Cmd + Z` / `Shift + Z` | Undo / Redo |
| `1` / `2` / `3` / `4` | Switch Stage (Source / Cut / Output Setup / Output) |
| `?` | Toggle Keyboard Shortcuts overlay |

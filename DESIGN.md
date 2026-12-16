---
name: DocuDetector
colors:
  surface: '#031427'
  surface-dim: '#031427'
  surface-bright: '#2a3a4f'
  surface-container-lowest: '#000f21'
  surface-container-low: '#0b1c30'
  surface-container: '#102034'
  surface-container-high: '#1b2b3f'
  surface-container-highest: '#26364a'
  on-surface: '#d3e4fe'
  on-surface-variant: '#c6c6cd'
  inverse-surface: '#d3e4fe'
  inverse-on-surface: '#213145'
  outline: '#909097'
  outline-variant: '#45464d'
  surface-tint: '#bec6e0'
  primary: '#bec6e0'
  on-primary: '#283044'
  primary-container: '#0f172a'
  on-primary-container: '#798098'
  inverse-primary: '#565e74'
  secondary: '#bcc7de'
  on-secondary: '#263143'
  secondary-container: '#3e495d'
  on-secondary-container: '#aeb9d0'
  tertiary: '#68dba9'
  on-tertiary: '#003825'
  tertiary-container: '#001c10'
  on-tertiary-container: '#009366'
  error: '#ffb4ab'
  on-error: '#690005'
  error-container: '#93000a'
  on-error-container: '#ffdad6'
  primary-fixed: '#dae2fd'
  primary-fixed-dim: '#bec6e0'
  on-primary-fixed: '#131b2e'
  on-primary-fixed-variant: '#3f465c'
  secondary-fixed: '#d8e3fb'
  secondary-fixed-dim: '#bcc7de'
  on-secondary-fixed: '#111c2d'
  on-secondary-fixed-variant: '#3c475a'
  tertiary-fixed: '#85f8c4'
  tertiary-fixed-dim: '#68dba9'
  on-tertiary-fixed: '#002114'
  on-tertiary-fixed-variant: '#005137'
  background: '#031427'
  on-background: '#d3e4fe'
  surface-variant: '#26364a'
typography:
  headline-xl:
    fontFamily: Inter
    fontSize: 32px
    fontWeight: '600'
    lineHeight: 40px
    letterSpacing: -0.02em
  headline-lg:
    fontFamily: Inter
    fontSize: 24px
    fontWeight: '600'
    lineHeight: 32px
    letterSpacing: -0.01em
  headline-md:
    fontFamily: Inter
    fontSize: 18px
    fontWeight: '500'
    lineHeight: 24px
  body-lg:
    fontFamily: Inter
    fontSize: 16px
    fontWeight: '400'
    lineHeight: 24px
  body-md:
    fontFamily: Inter
    fontSize: 14px
    fontWeight: '400'
    lineHeight: 20px
  body-sm:
    fontFamily: Inter
    fontSize: 12px
    fontWeight: '400'
    lineHeight: 16px
  label-lg:
    fontFamily: Inter
    fontSize: 14px
    fontWeight: '500'
    lineHeight: 20px
  label-md:
    fontFamily: Inter
    fontSize: 12px
    fontWeight: '500'
    lineHeight: 16px
  label-sm:
    fontFamily: Inter
    fontSize: 11px
    fontWeight: '500'
    lineHeight: 14px
    letterSpacing: 0.05em
rounded:
  sm: 0.125rem
  DEFAULT: 0.25rem
  md: 0.375rem
  lg: 0.5rem
  xl: 0.75rem
  full: 9999px
spacing:
  gutter: 1.5rem
  margin: 2rem
  space-xs: 0.25rem
  space-sm: 0.5rem
  space-md: 1rem
  space-lg: 1.5rem
  space-xl: 2.5rem
---

## Brand & Style

This design system is engineered for high-stakes enterprise security environments, specifically tailored for an AI-driven fake document detection platform. The brand personality is authoritative, precise, analytical, and reassuring. It communicates absolute reliability and uncompromising defense against digital fraud.

The aesthetic philosophy draws from **Corporate / Modern** principles combined with **Minimalism**, prioritizing high functional density without cognitive overload. Every visual element—from the restrained use of secure emeralds and warning ambers against deep slate foundations—reinforces institutional trust and operational clarity.

## Colors

The color architecture is built on a sophisticated dark mode palette that minimizes eye strain during intensive document analysis sessions while maximizing contrast for critical status indicators.

- **Primary & Surfaces:** Deep slate and navy tones (`#0F172A`, `#1E293B`) establish a secure, immersive canvas.
- **Semantic Accents:** Secure emerald (`#059669`) instantly validates authentic assets, while warning ambers and critical crimsons communicate anomalies and forged metadata with unambiguous urgency.
- **Neutrals:** Crisp grays (`#94A3B8`, `#F8FAFC`) provide exceptional legibility for dense data tables, telemetry readouts, and metadata logs.

## Typography

Typography functions as a precise instrument for data hierarchy and rapid threat assessment. Utilizing **Inter**, the type scale delivers exceptional legibility across dense analytics dashboards, document inspection viewports, and audit logs. 

All numerical data, confidence scores, and cryptographic hashes must utilize tabular lining figures to maintain vertical alignment in comparison tables. Maintain strict adherence to weight contrasts to distinguish metadata labels from variable values.

## Layout & Spacing

The layout utilizes a structured **12-column fluid grid system** optimized for desktop-first enterprise operations, scaling gracefully down to tablet viewports for mobile audit teams. 

- **Gutters & Margins:** Generous gutters (`1.5rem`) separate complex diagnostic panels, while responsive outer margins (`2rem` desktop, `1rem` mobile) frame the workspace.
- **Information Density:** Component spacing relies on a strict 4px base scale (`space-xs` to `space-xl`) to balance information density with breathing room, ensuring critical AI confidence scores and document heuristics are scannable at a glance.

## Elevation & Depth

Visual hierarchy is established primarily through **tonal layering** and **low-contrast outlines**, supplemented by restrained ambient shadows. 

Surfaces elevate from the deepest background slate to floating modal containers using subtle luminance shifts rather than heavy drop shadows. Interactive surfaces employ crisp, 1px ghost borders (`#334155`) to delineate control zones. When elements achieve elevated focus state or represent floating toolbars, apply ultra-soft, low-opacity dark shadows (`0 10px 25px -5px rgba(0, 0, 0, 0.4)`) to anchor them cleanly above the workspace canvas.

## Shapes

The design system enforces a **Soft** roundedness level (`roundedness: 1`), utilizing a base radius of `0.25rem` (4px) for standard inputs, badges, and buttons, scaling up to `0.5rem` (`rounded-lg`) for cards and containers. 

This restrained corner radius communicates industrial precision and technical capability. Avoid overly organic curves or pill-shaped containers outside of micro-badges and status tags, ensuring the UI maintains an authoritative, enterprise-grade posture.

## Components

### Buttons
Buttons must communicate clear hierarchy: Primary actions use solid secure fills (`#059669` or high-contrast slate), secondary actions employ ghost outlines with hover states, and destructive/flagging actions use warning ambers or crimsons. Include subtle focus rings for accessibility compliance.

### Chips & Badges
Essential for document classification tags (e.g., "Authentic", "Tampered", "High Risk"). Pair a muted background tint with a crisp semantic text color and a 1px border.

### Input Fields & Search
Designed for high-speed document querying and metadata filtering. Inputs feature dark slate backgrounds (`#1E293B`), subtle inner depth, and clear placeholder states with instant validation indicators.

### Cards & Document Viewports
Modular containers framing document previews, AI confidence graphs, and forensics telemetry. Cards feature subtle tonal differentiation against the background with a 1px structural border.

### Specialized Security Components
- **Confidence Meters:** Linear progress bars split into color-coded gradient thresholds (Green: 90-100%, Amber: 70-89%, Red: <70%).
- **Metadata Inspection Trees:** Collapsible, monospaced data rows displaying EXIF data and cryptographic signatures with inline diff highlighting.
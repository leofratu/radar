# SAM Battery Simulator

A hardcore, engineering-level Surface-to-Air Missile (SAM) Battery and Radar simulator running entirely in a terminal TUI. Built with real radar physics — the full radar range equation, volumetric weather attenuation, Active Radar Homing (ARH) missiles, Electronic Warfare (EW), and SEAD/ARM threats.

```
┌─────────────────────────────────┬────────────────────────┐
│                                 │  BATTERY STATUS        │
│         PPI SCOPE               ├────────────────────────┤
│      (early warning)            │  FIRE CONTROL RADAR    │
│                                 ├────────────────────────┤
│   [target blips, weather,       │  WEAPONS / MISSILES    │
│    chaff, missiles]             ├────────────────────────┤
│                                 │  DAMAGE / REPAIR       │
│                                 ├────────────────────────┤
└─────────────────────────────────│  MESSAGES              │
═══════════════════════════════════════════════════════════
CMD > _
```

---

## Features

### Radar Systems
- **AN/FPS-20 Search Radar** — Full monostatic radar equation, 2D cosecant-squared fan beam (30° elevation), 6 RPM rotation, MTI pulse cancellation, phosphor persistence on PPI scope
- **AN/MPQ-46 HPIR Fire Control Radar** — X-band CW illuminator, α-β tracking filter, finite slew rate (120°/s), Doppler notch vulnerability, SNR-based lock quality

### Missile Guidance
- **ARH SAM Interceptors** — Two-stage motor (200 kN boost + 120 kN sustain), pure-pursuit launch phase transitioning to Proportional Navigation, SARH → PITBULL seeker handover at 15 km
- **Seeker Physics** — Ku-band (15 GHz) onboard radar, computes own SNR via radar equation, 20-frame grace counter prevents single-pulse fades from breaking lock
- **Engagement Envelope** — Realistic ~55 NM max range at high altitude; targets beyond envelope are correctly missed

### Electronic Warfare
- **Noise Jammers** — Burn-through calculation, jammer noise raises receiver noise floor
- **Chaff Bundles** — 800 m² RCS, drift downwind, confuse ARH seeker when RCS >> target
- **SEAD/ARM Threats** — Enemy aircraft fire Anti-Radiation Missiles at your radar; 60-second repair timer if hit

### Physics Engine
- **Radar Equation** — Full `Pt * Gt² * λ² * σ / ((4π)³ * R⁴ * L)` with system losses
- **Scintillation** — Symmetric ±4 dB log-normal fading (Swerling 1 model), mean RCS preserved
- **Volumetric Weather** — 3D moving storm cells, rain attenuation ray-cast along propagation path, PPI clutter rendering
- **Atmospheric Drag** — Exponential density model `ρ = 1.225 * exp(-z/8500)` applied per sub-step
- **Aspect-Dependent RCS** — 22 aircraft types with nose/tail/beam/quartering profiles

### TUI Console
- Curses-based, non-blocking, minimum **120×38** terminal
- PPI scope with range rings, sweep line, weather blobs, jamming strobes, chaff clouds, missile tracks, ARM indicators
- Live panels: Battery Status, FCR State, Weapons, Damage/Repair, Message Log
- Command line at bottom

---

## Requirements

```
Python 3.9+
numpy
```

Install dependencies:
```bash
pip install -r requirements.txt
```

---

## Running

```bash
python main.py
```

Terminal must be at least **120 columns × 38 rows**.

---

## Commands

### Spawn & Scenarios
| Command | Description |
|---------|-------------|
| `spawn <type> <rng_nm> <brg> <alt_ft> <hdg> <spd_kts>` | Spawn aircraft |
| `random [type]` | Spawn random patrol |
| `scenario soviet-raid` | 8-aircraft Soviet strike package |
| `scenario sead` | SEAD attack (F-4 Phantoms + escort) |
| `scenario stealth-raid` | 3× F-117 through storm system |
| `scenario package` | Full Cold War strike package |
| `scenario wild-weasel` | Dedicated SEAD flight, split sectors |
| `list` | Show all aircraft types |

**Spawn example:**
```
spawn mig21 50 090 25000 270 480
```
Spawns a MiG-21 at 50 NM, bearing 090°, altitude 25,000 ft, heading 270°, 480 knots.

### Engagement
| Command | Description |
|---------|-------------|
| `lock <id>` | Designate track to FCR |
| `unlock` | Release FCR lock |
| `fire` | Launch 1 missile |
| `salvo` | Launch 2 missiles |

### Radar Control
| Command | Description |
|---------|-------------|
| `freq <GHz>` | Change transmit frequency |
| `pwr <MW>` | Set peak transmit power |
| `mti` | Toggle MTI clutter filter |
| `gain <0-100>` | Set receiver gain |
| `+` / `-` | Zoom PPI in / out (50 NM steps) |

### Utility
| Command | Description |
|---------|-------------|
| `weather` | Spawn a random storm cell |
| `status` | Print target/missile/radar counts |
| `clear` | Remove all targets and missiles |
| `help` | Show command reference |
| `quit` | Exit |

---

## Aircraft Types

| Type | Description | RCS |
|------|-------------|-----|
| `mig21` | MiG-21 Fishbed | 0.8–5 m² |
| `mig25` | MiG-25 Foxbat | 8–25 m² |
| `mig29` | MiG-29 Fulcrum | 3–15 m² |
| `su7` | Su-7 Fitter | 2–10 m² |
| `su15` | Su-15 Flagon | 3–15 m² |
| `su24` | Su-24 Fencer | 4–18 m² |
| `tu22` | Tu-22 Blinder | 15–60 m² |
| `tu95` | Tu-95 Bear | 20–80 m² |
| `tu160` | Tu-160 Blackjack | 15–50 m² |
| `b52` | B-52 Stratofortress | 25–100 m² |
| `b1b` | B-1B Lancer | 0.75–5 m² |
| `f4` | F-4 Phantom | 5–20 m² |
| `f111` | F-111 Aardvark | 3–12 m² |
| `a6` | A-6 Intruder | 3–12 m² |
| `f117` | F-117 Nighthawk | 0.003 m² (stealth) |
| `b2` | B-2 Spirit | 0.001 m² (stealth) |
| `e3` | E-3 Sentry AWACS | 30–100 m² |
| `kc135` | KC-135 Tanker | 15–50 m² |

---

## Physics Reference

### Radar Range Equation
```
SNR = (Pt * Gt² * λ² * σ) / ((4π)³ * R⁴ * L * kTBF)
```
- `Pt` — Peak transmit power (W)
- `Gt` — Antenna gain (linear)
- `λ` — Wavelength (m)
- `σ` — Target RCS (m²)
- `R` — Range (m)
- `L` — System losses (linear)
- `kTBF` — Thermal noise power

### FCR Lock Quality
Lock quality (0–1) ramps up at 0.25–0.4 /s when SNR > 10 dB, holds when marginal (4–10 dB) with a 20-frame grace window, decays at 0.04–0.12 /s on prolonged poor SNR.

### Missile Guidance
- **Boost phase (0–3s):** 200 kN thrust along launch-LOS unit vector
- **Sustain phase (3–22s):** 120 kN along velocity vector
- **Pure pursuit (0–2s or spd < 200 m/s):** Steer directly at target
- **PN phase:** `a = N * Vc * ωLOS` — lateral acceleration = nav-ratio × closing-speed × LOS-rotation-rate
- **PITBULL:** Activates at 15 km — seeker computes own radar equation, 20-frame blind grace

### Doppler Notch
- **Search radar (MTI):** Velocity response function; targets with near-zero radial velocity are cancelled
- **FCR (CW):** Notch penalty applies only when `|Vr| < 15 m/s` (beam-on target) — hard to separate from ground clutter

---

## Architecture

```
radar-sim/
├── main.py              # Main loop, curses wrapper, command dispatcher
├── core/
│   ├── radar.py         # AN/FPS-20 search radar definition
│   ├── fcr.py           # AN/MPQ-46 FCR, alpha-beta tracker
│   ├── antenna.py       # Beam pattern, gain, slew
│   ├── transmitter.py   # Pulse/CW transmitter params
│   └── receiver.py      # Noise figure, bandwidth, noise power
├── physics/
│   ├── propagation.py   # Radar equation, horizon math
│   ├── rcs.py           # 22-aircraft RCS library, scintillation
│   ├── doppler.py       # MTI processor, blind velocities
│   ├── weather.py       # 3D storm cells, rain attenuation ray-cast
│   └── ew.py            # Chaff bundles, noise jammers, EW manager
├── weapons/
│   └── missile.py       # ARH missile kinematics, PN guidance, ARM
├── targets/
│   ├── aircraft.py      # Target kinematics, RWR, evasion AI
│   └── spawner.py       # TargetManager, ScenarioGenerator
└── display/
    ├── tui.py           # Curses TUI, 5-panel layout
    └── ppi.py           # PPI scope data, phosphor persistence
```

---

## Operator Tips

1. **Radar tracks appear after the sweep line passes over the target** — each revolution takes 10 seconds (6 RPM). Targets close to max detection range will flicker due to scintillation fading.

2. **Lock before firing** — use `lock <id>` on a detected track. FCR needs ~4 seconds to build lock quality to 0.75+ before `fire` is accepted.

3. **Stealth targets (F-117, B-2)** won't appear on the PPI. Try `freq 0.5` (VHF) and `mti off` to attempt low-frequency detection — reduced gain but stealth coatings are less effective at longer wavelengths.

4. **Doppler notch evasion** — targets may turn 90° to the radar bearing, killing their radial velocity. The FCR notch warning indicator will flash. Fire early or salvo fire before they notch.

5. **ARM threats** — F-4 Phantom and A-6 Intruder variants are ARM-capable. If one gets within 80 NM and your radar is emitting, it may fire. Consider `pwr 0.1` (low power) or shut down briefly to break their seeker lock.

6. **Weather** — storm cells attenuate both search radar and FCR. Heavy rain (▒ symbol) can mask bombers. Missiles also lose seeker SNR through storms.

---

## License

MIT

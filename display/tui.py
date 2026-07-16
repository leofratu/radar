"""
SAM Battery Operator Console - Curses TUI

Layout hard guarantees:
  usable_h = max_y - 3
  Bottom 3 rows reserved: suggestion strip | separator | CMD line
  All panels y+h <= usable_h; never draw outside panel rects.
"""

import curses
import math
from typing import Dict, List, Optional, Tuple

from .ppi import PPIDisplay


# (command text shown / completed, short help)
COMMAND_CATALOG: List[Tuple[str, str]] = [
    ("lock <id>", "lock FCR on track id"),
    ("unlock", "drop FCR lock"),
    ("fire", "launch selected missile"),
    ("salvo", "fire multiple"),
    ("radar", "open radar control panel"),
    ("pwr 2.0", "set peak power MW (0.5–5)"),
    ("freq 1.3", "set search freq GHz"),
    ("mti", "toggle MTI filter"),
    ("gain 80", "PPI gain 0–100%"),
    ("+", "zoom in PPI range"),
    ("-", "zoom out PPI range"),
    ("ammo", "show magazine status"),
    ("reload", "start magazine reload"),
    ("reload all", "reload all variants"),
    ("scenario mass-raid", "spawn mass raid"),
    ("scenario sead", "SEAD attack"),
    ("scenario stealth-raid", "stealth raid"),
    ("scenario package", "strike package"),
    ("scenario wild-weasel", "wild weasel"),
    ("scenario mixed-threat", "mixed threat"),
    ("status", "radar/FCR status"),
    ("list", "list tracks"),
    ("clear", "clear tracks"),
    ("weather", "weather status"),
    ("missile list", "list missile variants"),
    ("help", "command help"),
    ("quit", "exit simulation"),
]


class CursesTUI:
    MIN_W = 80
    MIN_H = 24
    # suggestion strip + separator + command line
    CMD_ROWS = 3

    # Radar modal field order
    RADAR_FIELDS = ("power", "freq", "mti", "gain", "range")

    def __init__(self, ppi: PPIDisplay):
        self.ppi = ppi
        self.stdscr = None
        self.has_colors = False
        self.command_buffer = ""
        self.messages: List[str] = []
        # "console" | "radar"
        self.mode = "console"
        self._radar_sel = 0  # selected field index in radar modal
        self._suggest_idx = 0  # cycle index among current matches
        self._last_suggestions: List[Tuple[str, str]] = []

    def init_curses(self, stdscr):
        self.stdscr = stdscr
        try:
            curses.start_color()
            curses.use_default_colors()
            curses.init_pair(1, curses.COLOR_GREEN, -1)
            curses.init_pair(2, curses.COLOR_GREEN, -1)
            curses.init_pair(3, curses.COLOR_WHITE, -1)
            curses.init_pair(4, curses.COLOR_RED, -1)
            curses.init_pair(5, curses.COLOR_CYAN, -1)
            curses.init_pair(6, curses.COLOR_YELLOW, -1)
            curses.init_pair(7, curses.COLOR_BLUE, -1)
            curses.init_pair(8, curses.COLOR_MAGENTA, -1)
            self.has_colors = True
        except curses.error:
            pass
        try:
            curses.curs_set(0)
        except curses.error:
            pass
        self.stdscr.nodelay(1)
        self.stdscr.timeout(50)

    def c(self, n: int):
        return curses.color_pair(n) if self.has_colors else 0

    # ── safe drawing ──────────────────────────────────────────────

    def _box(self, win, y, x, h, w, title: str = ""):
        if h < 2 or w < 4:
            return
        try:
            win.hline(y, x + 1, curses.ACS_HLINE, max(0, w - 2))
            win.hline(y + h - 1, x + 1, curses.ACS_HLINE, max(0, w - 2))
            win.vline(y + 1, x, curses.ACS_VLINE, max(0, h - 2))
            win.vline(y + 1, x + w - 1, curses.ACS_VLINE, max(0, h - 2))
            win.addch(y, x, curses.ACS_ULCORNER)
            win.addch(y, x + w - 1, curses.ACS_URCORNER)
            win.addch(y + h - 1, x, curses.ACS_LLCORNER)
            win.addch(y + h - 1, x + w - 1, curses.ACS_LRCORNER)
        except curses.error:
            pass
        if title:
            label = f" {title} "[: max(0, w - 4)]
            try:
                win.addstr(y, x + 2, label, curses.A_BOLD | self.c(3))
            except curses.error:
                pass

    def _put(self, win, y, x, text, attr=0):
        """Write text clipped to window; never raises."""
        try:
            max_y, max_x = win.getmaxyx()
            if y < 0 or y >= max_y or x < 0 or x >= max_x:
                return
            room = max_x - x
            if room <= 0:
                return
            win.addstr(y, x, str(text)[:room], attr)
        except curses.error:
            pass

    def _put_in(self, win, oy, ox, h, w, row, col, text, attr=0):
        """Write inside a panel rect (content coords relative to panel origin).
        Borders occupy row 0 and h-1, col 0 and w-1 — content is 1..h-2, 1..w-2.
        """
        y = oy + row
        x = ox + col
        if row < 0 or col < 0 or row >= h or col >= w:
            return
        # Clip to panel interior when on border rows we still allow (caller controls)
        room = (ox + w) - x
        if room <= 0:
            return
        self._put(win, y, x, str(text)[:room], attr)

    # ── layout ────────────────────────────────────────────────────

    def _layout(self, max_y: int, max_x: int) -> Dict:
        """Non-overlapping panels. Bottom CMD_ROWS reserved for suggestions+sep+cmd."""
        usable_h = max(0, max_y - self.CMD_ROWS)
        # Right column width
        right_w = max(36, min(52, max_x // 3 + 6))
        if max_x - right_w < 28:
            right_w = max(24, max_x // 3)
        left_w = max_x - right_w

        max_from_width = max(5, (left_w - 4) // 2)
        size = min(max(0, usable_h - 2), max_from_width)
        if size % 2 == 0:
            size -= 1
        size = max(5, size) if usable_h >= 7 else max(3, size)
        ppi_h = min(usable_h, size + 2)
        ppi_w = min(left_w, size * 2 + 4)

        weights = [16, 10, 7, 5, 8]  # batt, fcr, wpn, dmg, log
        total_w = sum(weights)
        if usable_h <= 0:
            raw = [0] * 5
        else:
            raw = [max(3, int(usable_h * wt / total_w)) for wt in weights]
            while sum(raw) < usable_h:
                raw[0] += 1
            while sum(raw) > usable_h:
                for i in sorted(range(1, len(raw)), key=lambda i: -raw[i]):
                    if raw[i] > 3:
                        raw[i] -= 1
                        break
                else:
                    if raw[0] > 3:
                        raw[0] -= 1
                    else:
                        break

        # Guarantee every panel ends at or before usable_h
        def clamp_panel(y, h):
            if y >= usable_h:
                return y, 0
            return y, min(h, usable_h - y)

        by, bh = clamp_panel(0, raw[0])
        fy, fh = clamp_panel(by + bh, raw[1])
        wy, wh = clamp_panel(fy + fh, raw[2])
        dy, dh = clamp_panel(wy + wh, raw[3])
        ly, lh = clamp_panel(dy + dh, usable_h - (dy + dh))
        py, ph = clamp_panel(0, ppi_h)
        panels = {
            "ppi": (py, 0, ph, ppi_w),
            "batt": (by, ppi_w, bh, max_x - ppi_w),
            "fcr": (fy, ppi_w, fh, max_x - ppi_w),
            "wpn": (wy, ppi_w, wh, max_x - ppi_w),
            "dmg": (dy, ppi_w, dh, max_x - ppi_w),
            "log": (ly, ppi_w, lh, max_x - ppi_w),
            "suggest_y": max_y - 3,
            "sep_y": max_y - 2,
            "cmd_y": max_y - 1,
            "size": size,
            "usable_h": usable_h,
            "max_x": max_x,
            "max_y": max_y,
        }
        return panels

    # ── suggestions ───────────────────────────────────────────────

    def _match_suggestions(self, buf: str) -> List[Tuple[str, str]]:
        buf = (buf or "").strip().lower()
        if not buf:
            # Default tips when empty
            return [
                ("radar", "radar control panel"),
                ("lock <id>", "lock FCR on track"),
                ("fire", "launch missile"),
                ("scenario mass-raid", "spawn mass raid"),
                ("pwr 2.0", "set peak power MW"),
            ]
        scored: List[Tuple[int, Tuple[str, str]]] = []
        for cmd, help_s in COMMAND_CATALOG:
            cl = cmd.lower()
            if cl.startswith(buf) or buf in cl:
                # Prefer prefix matches
                score = 0 if cl.startswith(buf) else 1
                scored.append((score, (cmd, help_s)))
            elif any(tok.startswith(buf) for tok in cl.split()):
                scored.append((2, (cmd, help_s)))
        scored.sort(key=lambda x: (x[0], x[1][0]))
        # Dedupe preserving order
        seen = set()
        out: List[Tuple[str, str]] = []
        for _, item in scored:
            if item[0] not in seen:
                seen.add(item[0])
                out.append(item)
            if len(out) >= 5:
                break
        return out

    def _complete_first(self) -> None:
        matches = self._match_suggestions(self.command_buffer)
        if not matches:
            return
        idx = self._suggest_idx % len(matches) if matches else 0
        text = matches[idx][0]
        # If template has <…>, complete only the fixed prefix
        if "<" in text:
            text = text.split("<", 1)[0]
        self.command_buffer = text

    # ── render ────────────────────────────────────────────────────

    def render(
        self,
        targets_data: List[Dict],
        radar_status: Dict,
        fcr_status: Dict,
        missiles_data: List[Dict],
        weather_data: List[Dict],
        chaff_data: List[Dict],
        jamming_data: List[Dict],
        arms_data: List[Dict],
        damage_status: Dict,
        time_utc: str,
        terrain_data: Optional[List[Dict]] = None,
        threat_status: Optional[Dict] = None,
        magazine_status: Optional[Dict] = None,
        radar_panel: Optional[Dict] = None,
    ):
        if not self.stdscr:
            return
        max_y, max_x = self.stdscr.getmaxyx()
        w = self.stdscr

        if max_y < 12 or max_x < 40:
            w.erase()
            self._put(
                w,
                0,
                0,
                f"Terminal too small ({max_x}x{max_y}). Resize to ~100x30+.",
                self.c(4),
            )
            w.refresh()
            return

        terrain_data = terrain_data or []
        threat_status = threat_status or {}
        magazine_status = magazine_status or {}
        lay = self._layout(max_y, max_x)
        w.erase()

        if self.mode == "radar":
            self._draw_radar_panel(
                w, lay, radar_status, radar_panel, fcr_status
            )
        else:
            oy, ox, ph, pw = lay["ppi"]
            if ph >= 2 and pw >= 4:
                self._draw_ppi(
                    w,
                    lay["size"],
                    pw,
                    ph,
                    oy,
                    ox,
                    fcr_status,
                    missiles_data,
                    weather_data,
                    chaff_data,
                    jamming_data,
                    arms_data,
                    targets_data,
                    terrain_data,
                )

            oy, ox, h, ww = lay["batt"]
            if h >= 2 and ww >= 4:
                self._draw_battery(
                    w, radar_status, time_utc, targets_data, h, ww, oy, ox, threat_status
                )

            oy, ox, h, ww = lay["fcr"]
            if h >= 2 and ww >= 4:
                self._draw_fcr(w, fcr_status, h, ww, oy, ox)

            oy, ox, h, ww = lay["wpn"]
            if h >= 2 and ww >= 4:
                self._draw_weapons(
                    w, missiles_data, h, ww, oy, ox, radar_status, magazine_status
                )

            oy, ox, h, ww = lay["dmg"]
            if h >= 2 and ww >= 4:
                self._draw_damage(w, damage_status, h, ww, oy, ox, threat_status)

            oy, ox, h, ww = lay["log"]
            if h >= 2 and ww >= 4:
                self._draw_log(w, h, ww, oy, ox)

        self._draw_cmdline(w, lay, fcr_status)
        w.refresh()

    # ── radar modal ───────────────────────────────────────────────

    def _radar_values(
        self, radar_status: Dict, radar_panel: Optional[Dict]
    ) -> Dict:
        rp = radar_panel or {}
        # Prefer explicit radar_panel; fall back to radar_status / ppi
        power = rp.get("power_mw")
        if power is None:
            power = radar_status.get("power_mw", 0.0)
        freq = rp.get("freq_ghz")
        if freq is None:
            freq = radar_status.get("freq_ghz", 1.3)
        mti = rp.get("mti_on")
        if mti is None:
            mti = bool(self.ppi.mti_enabled)
        gain = rp.get("gain_pct")
        if gain is None:
            gain = self.ppi.gain_pct
        range_nm = rp.get("range_nm")
        if range_nm is None:
            range_nm = self.ppi.range_scale_nm
        return {
            "power_mw": float(power or 0.0),
            "freq_ghz": float(freq or 0.0),
            "mti_on": bool(mti),
            "gain_pct": int(gain or 0),
            "range_nm": float(range_nm or 100.0),
            "det_threshold_db": rp.get("det_threshold_db"),
            "note": rp.get("note") or "",
        }

    def _bar(self, frac: float, width: int = 10) -> str:
        frac = max(0.0, min(1.0, frac))
        filled = int(round(frac * width))
        return "█" * filled + "░" * (width - filled)

    def _draw_radar_panel(self, w, lay, radar_status, radar_panel, fcr_status):
        uh = lay["usable_h"]
        mx = lay["max_x"]
        if uh < 4 or mx < 20:
            self._put(w, 0, 0, "Resize for radar panel", self.c(4))
            return

        # Full usable-area panel
        self._box(w, 0, 0, uh, mx, "RADAR CONTROL")
        vals = self._radar_values(radar_status, radar_panel)
        sel = max(0, min(self._radar_sel, len(self.RADAR_FIELDS) - 1))
        self._radar_sel = sel

        # Power 0–5 MW, freq display 0.5–3 GHz, gain 0–100
        pwr_frac = vals["power_mw"] / 5.0
        freq_frac = (vals["freq_ghz"] - 0.5) / (3.0 - 0.5)
        gain_frac = vals["gain_pct"] / 100.0

        def mark(i: int) -> str:
            return ">" if i == sel else " "

        lines = [
            "",
            "  SEARCH (AN/FPS-20)",
            "",
            f" {mark(0)} Peak Power   [{self._bar(pwr_frac)}] "
            f"{vals['power_mw']:4.1f} MW   effect: detection range / SNR",
            f" {mark(1)} Frequency    [{self._bar(freq_frac)}] "
            f"{vals['freq_ghz']:4.2f} GHz  effect: stealth RCS / MTI blind speed",
            f" {mark(2)} MTI          [ {'ON ' if vals['mti_on'] else 'OFF'} ]"
            f"              effect: reject slow clutter / ground",
            f" {mark(3)} PPI Gain     [{self._bar(gain_frac)}] "
            f"{vals['gain_pct']:3d}%      effect: paint brightness / CFAR",
            f" {mark(4)} PPI Range    {vals['range_nm']:5.0f} NM   (+/-)   "
            f"effect: scope scale only",
            "",
        ]

        thr = vals.get("det_threshold_db")
        note = vals.get("note") or ""
        live_bits = []
        if thr is not None:
            try:
                live_bits.append(f"det_threshold {float(thr):.1f} dB")
            except (TypeError, ValueError):
                live_bits.append(f"det_threshold {thr}")
        if note:
            live_bits.append(str(note))
        # FCR SNR as last SNR hint if available
        snr = None
        if fcr_status:
            snr = fcr_status.get("lock_snr_db")
        if snr is not None and snr > -90:
            live_bits.append(f"last SNR {float(snr):.1f} dB")

        lines.append("  Keys: ←/→ adjust selected   ↑/↓ select field")
        lines.append("        m = toggle MTI   Enter / Esc / q = back to console")
        if live_bits:
            lines.append("  Live: " + "  |  ".join(live_bits))
        else:
            lines.append("  Live: (no threshold/SNR hint)")

        # Low-power warning
        if vals["power_mw"] < 1.0:
            lines.append("  WARN: LOW POWER — fewer paints / shorter detection")
        elif vals["power_mw"] > 4.0:
            lines.append("  NOTE: HIGH POWER — better SNR, louder ESM signature")

        content_rows = uh - 2
        for i, line in enumerate(lines[:content_rows]):
            attr = self.c(3)
            # highlight selected field line
            field_line_map = {0: 3, 1: 4, 2: 5, 3: 6, 4: 7}
            if i in field_line_map.values() and i == field_line_map.get(sel):
                attr = self.c(1) | curses.A_BOLD
            elif line.startswith("  WARN"):
                attr = self.c(4) | curses.A_BOLD
            elif line.startswith("  NOTE") or line.startswith("  Live"):
                attr = self.c(6)
            elif line.startswith("  Keys") or line.startswith("        "):
                attr = self.c(2)
            elif "SEARCH" in line:
                attr = self.c(5) | curses.A_BOLD
            self._put_in(w, 0, 0, uh, mx, 1 + i, 1, line[: max(0, mx - 2)], attr)

    # ── main panels ───────────────────────────────────────────────

    def _polar_to_screen(
        self, cy, cx, ry, rx, range_m: float, bearing_deg: float, range_scale_nm: float
    ) -> Tuple[int, int, float]:
        rpct = (range_m / 1852.0) / max(range_scale_nm, 1.0)
        ar = math.radians(bearing_deg)
        py = cy - int(rpct * ry * math.cos(ar))
        px = cx + int(rpct * rx * 2 * math.sin(ar))
        return py, px, rpct

    def _draw_ppi(
        self,
        w,
        size,
        width,
        height,
        oy,
        ox,
        fcr_status,
        missiles,
        weather,
        chaff,
        jamming,
        arms,
        targets_data,
        terrain_data=None,
    ):
        rng = self.ppi.range_scale_nm
        self._box(w, oy, ox, height, width, f"PPI  [{rng:.0f} NM]  +/- zoom")

        cy = oy + height // 2
        cx = ox + width // 2
        ry = max(1, (height - 2) // 2)
        rx = max(1, (width - 4) // 4)

        # Range rings
        for ring in range(1, self.ppi.num_range_rings + 1):
            rry = int((ring / self.ppi.num_range_rings) * ry)
            rrx = int((ring / self.ppi.num_range_rings) * rx)
            for angle in range(0, 360, 5):
                rad = math.radians(angle)
                py = cy - int(rry * math.cos(rad))
                px = cx + int(rrx * 2 * math.sin(rad))
                if oy + 1 <= py < oy + height - 1 and ox + 1 <= px < ox + width - 1:
                    self._put(w, py, px, ".", self.c(5))

        # Crosshairs
        for i in range(1, ry + 1):
            for py, px in (
                (cy - i, cx),
                (cy + i, cx),
                (cy, cx - i * 2),
                (cy, cx + i * 2),
            ):
                if oy + 1 <= py < oy + height - 1 and ox + 1 <= px < ox + width - 1:
                    self._put(w, py, px, ":", self.c(5))

        terrain_attr = self.c(6) | curses.A_DIM
        for feat in terrain_data or []:
            py, px, rpct = self._polar_to_screen(
                cy, cx, ry, rx, feat["range_m"], feat["bearing_deg"], rng
            )
            if rpct > 1.05:
                continue
            radius_m = float(feat.get("radius_m") or 0.0)
            height_m = float(feat.get("height_m") or 0.0)
            if height_m >= 200 or radius_m >= 1500:
                char = "^" if height_m >= 400 else "n"
            else:
                char = "·"
            brad = 0
            if radius_m > 0:
                brad = max(0, int((radius_m / 1852.0) / max(rng, 1) * ry * 0.35))
            for dy in range(-brad, brad + 1):
                for dx in range(-brad * 2, brad * 2 + 1):
                    if brad and (
                        (dy / max(brad, 1)) ** 2
                        + ((dx / 2) / max(brad, 1)) ** 2
                        > 1.0
                    ):
                        continue
                    ty2, tx2 = py + dy, px + dx
                    if (
                        oy + 1 <= ty2 < oy + height - 1
                        and ox + 1 <= tx2 < ox + width - 1
                    ):
                        self._put(w, ty2, tx2, char, terrain_attr)

        for wx_cell in weather:
            py, px, rpct = self._polar_to_screen(
                cy, cx, ry, rx, wx_cell["range_m"], wx_cell["bearing_deg"], rng
            )
            if rpct > 1.05:
                continue
            brad_y = max(1, int((wx_cell["radius_m"] / 1852.0) / max(rng, 1) * ry))
            brad_x = max(1, brad_y)
            char = "▒" if wx_cell.get("intensity", 0) > 20 else "░"
            for dy in range(-brad_y, brad_y + 1):
                for dx in range(-brad_x * 2, brad_x * 2 + 1):
                    if (dy / max(brad_y, 1)) ** 2 + (
                        (dx / 2) / max(brad_x, 1)
                    ) ** 2 <= 1.0:
                        ty2, tx2 = py + dy, px + dx
                        if (
                            oy + 1 <= ty2 < oy + height - 1
                            and ox + 1 <= tx2 < ox + width - 1
                        ):
                            self._put(w, ty2, tx2, char, self.c(7))

        for jm in jamming:
            ar = math.radians(jm["bearing_deg"])
            for r in range(1, ry + 1):
                py = cy - int(r * math.cos(ar))
                px = cx + int(r * 2 * math.sin(ar))
                if oy + 1 <= py < oy + height - 1 and ox + 1 <= px < ox + width - 1:
                    self._put(w, py, px, "|", self.c(8) | curses.A_BOLD)

        for ch in chaff:
            py, px, rpct = self._polar_to_screen(
                cy, cx, ry, rx, ch["range_m"], ch["bearing_deg"], rng
            )
            if rpct > 1.0:
                continue
            if oy + 1 <= py < oy + height - 1 and ox + 1 <= px < ox + width - 1:
                self._put(w, py, px, "*", self.c(8))

        ar = math.radians(self.ppi.sweep_angle_deg)
        for r in range(1, ry + 1):
            py = cy - int(r * math.cos(ar))
            px = cx + int(r * 2 * math.sin(ar))
            if oy + 1 <= py < oy + height - 1 and ox + 1 <= px < ox + width - 1:
                self._put(w, py, px, "/", self.c(1) | curses.A_BOLD)

        clock = self.ppi._clock_s
        locked_id = fcr_status.get("locked_target_id")
        for hit in self.ppi.hits:
            age = clock - hit["timestamp"]
            if age < 0 or age > self.ppi.phosphor_persistence_sec:
                continue
            py, px, rpct = self._polar_to_screen(
                cy, cx, ry, rx, hit["range_m"], hit["bearing_deg"], rng
            )
            if rpct > 1.0:
                continue
            if not (oy + 1 <= py < oy + height - 1 and ox + 1 <= px < ox + width - 1):
                continue
            is_locked = hit.get("target_id") is not None and hit["target_id"] == locked_id
            if is_locked:
                char, attr = "X", self.c(4) | curses.A_BOLD | curses.A_BLINK
            else:
                char = hit.get("brightness") or "*"
                if char == " ":
                    char = "·"
                if char in ("·", "+") and age < self.ppi.phosphor_persistence_sec * 0.5:
                    char = "#"
                attr = (
                    self.c(1) | curses.A_BOLD
                    if age < self.ppi.phosphor_persistence_sec * 0.35
                    else self.c(1)
                )
            self._put(w, py, px, char, attr)
            tid = hit.get("target_id")
            if tid is not None and age < self.ppi.phosphor_persistence_sec * 0.6:
                self._put(
                    w,
                    py,
                    min(px + 1, ox + width - 3),
                    str(tid),
                    self.c(3) | curses.A_BOLD,
                )

        for t in targets_data:
            py, px, rpct = self._polar_to_screen(
                cy,
                cx,
                ry,
                rx,
                t["range_nm"] * 1852.0,
                t["bearing_deg"],
                rng,
            )
            if rpct > 1.0:
                continue
            if not (oy + 1 <= py < oy + height - 1 and ox + 1 <= px < ox + width - 1):
                continue
            tid = t["target_id"]
            if tid == locked_id:
                self._put(
                    w, py, px, "X", self.c(4) | curses.A_BOLD | curses.A_BLINK
                )
            else:
                self._put(w, py, px, "#", self.c(1) | curses.A_BOLD | curses.A_STANDOUT)
            self._put(
                w,
                py,
                min(px + 1, ox + width - 4),
                f"{tid}",
                self.c(3) | curses.A_BOLD,
            )

        for m in missiles:
            py, px, rpct = self._polar_to_screen(
                cy, cx, ry, rx, m["range_m"], m["bearing_deg"], rng
            )
            if rpct > 1.0:
                continue
            if oy + 1 <= py < oy + height - 1 and ox + 1 <= px < ox + width - 1:
                self._put(w, py, px, "^", self.c(6) | curses.A_BOLD)

        for arm in arms:
            py, px, rpct = self._polar_to_screen(
                cy, cx, ry, rx, arm["range_m"], arm["bearing_deg"], rng
            )
            if rpct > 1.0:
                continue
            if oy + 1 <= py < oy + height - 1 and ox + 1 <= px < ox + width - 1:
                self._put(w, py, px, "!", self.c(4) | curses.A_BOLD | curses.A_BLINK)

        mti_s = "ON" if self.ppi.mti_enabled else "OFF"
        n_hits = sum(1 for h in self.ppi.hits if h.get("target_id") is not None)
        status = (
            f" RNG:{rng:.0f}NM AZ:{self.ppi.sweep_angle_deg:03.0f} "
            f"MTI:{mti_s} HITS:{n_hits} TRK:{len(targets_data)} "
            f"[r]adar [+/-]zoom"
        )
        self._put(w, oy + height - 1, ox + 1, status[: max(0, width - 2)], self.c(3))

    def _draw_battery(
        self, w, status, time_utc, tracks, h, ww, oy, ox, threat_status=None
    ):
        self._box(w, oy, ox, h, ww, "TRACKS / BATTERY")
        if h < 4:
            return
        self._put(
            w,
            oy + 1,
            ox + 2,
            f"UTC {time_utc}  {status.get('freq_ghz', 0):.2f}GHz  "
            f"{status.get('power_mw', 0):.1f}MW  GAIN {self.ppi.gain_pct}%",
            self.c(3),
        )
        row0 = 2
        threat = threat_status or {}
        if threat and h >= 6:
            level = str(threat.get("level", "UNKNOWN"))
            closest = threat.get("closest_nm")
            arms_in = threat.get("arms_inbound")
            lvl_u = level.upper()
            t_attr = (
                self.c(4) | curses.A_BOLD
                if lvl_u in ("HIGH", "CRITICAL", "SEVERE", "RED")
                else self.c(6) | curses.A_BOLD
                if lvl_u in ("MED", "MEDIUM", "ELEVATED", "YELLOW", "WARN")
                else self.c(1)
            )
            parts = [f"THREAT {level}"]
            if closest is not None:
                parts.append(f"closest {float(closest):.0f}NM")
            if arms_in is not None:
                parts.append(f"ARMs {int(arms_in)}")
            self._put(w, oy + row0, ox + 2, "  ".join(parts)[: max(0, ww - 4)], t_attr)
            row0 += 1
        if h < row0 + 2:
            return
        self._put(
            w,
            oy + row0,
            ox + 2,
            "ID  TYPE      RNG  BRG  FL   SNR",
            self.c(3) | curses.A_UNDERLINE,
        )
        header_rows = row0 + 1
        track_slots = max(0, (h - 2) - header_rows)
        if not tracks:
            self._put(
                w,
                oy + header_rows,
                ox + 2,
                "No painted tracks — wait for sweep…",
                self.c(2),
            )
            if track_slots > 1:
                self._put(
                    w,
                    oy + header_rows + 1,
                    ox + 2,
                    "Then: lock <id>  |  radar (r)",
                    self.c(2),
                )
            return
        for i, t in enumerate(
            sorted(tracks, key=lambda x: x["range_nm"])[:track_slots]
        ):
            ew = ""
            if t.get("jamming"):
                ew += "J"
            if t.get("chaff"):
                ew += "C"
            row = (
                f"{t['target_id']:<3} {t['aircraft_type']:<8} "
                f"{t['range_nm']:>4.0f} {t['bearing_deg']:>03.0f} "
                f"{int(t['altitude_ft'] / 100):>4} {t['snr_db']:>4.0f}{ew}"
            )
            self._put(w, oy + header_rows + i, ox + 2, row[: max(0, ww - 4)], self.c(1))

    def _draw_fcr(self, w, fcr, h, ww, oy, ox):
        state = fcr.get("state", "STANDBY")
        sc = (
            self.c(4)
            if state == "TRACKING"
            else self.c(6)
            if state == "ACQUIRING"
            else self.c(2)
        )
        self._box(w, oy, ox, h, ww, "FIRE CONTROL (FCR)")
        if h < 3:
            return
        self._put(w, oy + 1, ox + 2, f"STATE : {state}", sc | curses.A_BOLD)

        q = float(fcr.get("lock_quality", 0.0) or 0.0)
        q = max(0.0, min(1.0, q))
        bar_w = max(8, min(18, ww - 18))
        filled = int(round(q * bar_w))
        bar = "█" * filled + "░" * (bar_w - filled)
        fire_ok = q >= 0.75
        q_attr = self.c(1) if fire_ok else self.c(6) if q > 0 else self.c(2)

        if state in ("TRACKING", "ACQUIRING"):
            self._put(
                w,
                oy + 2,
                ox + 2,
                f"LOCK  : [{bar}] {q * 100:5.1f}%  SNR {fcr.get('lock_snr_db', 0):.1f}dB",
                q_attr,
            )
            if h > 4:
                fire_s = "READY TO FIRE" if fire_ok else "WAIT (need ≥75%)"
                self._put(
                    w,
                    oy + 3,
                    ox + 2,
                    f"FIRE  : {fire_s}",
                    self.c(1) | curses.A_BOLD if fire_ok else self.c(6),
                )
            if h > 5:
                self._put(
                    w,
                    oy + 4,
                    ox + 2,
                    f"TGT   : ID={fcr.get('locked_target_id', '?')} "
                    f"({fcr.get('target_type', '?')})",
                    self.c(3),
                )
            if h > 6:
                self._put(
                    w,
                    oy + 5,
                    ox + 2,
                    f"RNG   : {fcr.get('target_range_nm', 0):.1f} NM   "
                    f"BRG {fcr.get('target_az_deg', 0):.0f}°  "
                    f"EL {fcr.get('target_el_deg', 0):.1f}°",
                    self.c(3),
                )
            if h > 7:
                self._put(
                    w,
                    oy + 6,
                    ox + 2,
                    f"SPD   : {fcr.get('target_speed_ktas', 0):.0f} kt  "
                    f"FL{int(fcr.get('target_alt_ft', 0) / 100)}",
                    self.c(3),
                )
            if h > 8 and fcr.get("in_notch"):
                self._put(
                    w,
                    oy + 7,
                    ox + 2,
                    "WARN  : DOPPLER NOTCH",
                    self.c(4) | curses.A_BOLD,
                )
        else:
            self._put(
                w,
                oy + 2,
                ox + 2,
                f"LOCK  : [{bar}] {q * 100:5.1f}%  (no target)",
                self.c(2),
            )
            if h > 4:
                self._put(
                    w,
                    oy + 3,
                    ox + 2,
                    f"AZ {fcr.get('current_az_deg', 0):.0f}°  "
                    f"EL {fcr.get('current_el_deg', 0):.0f}°",
                    self.c(2),
                )
            if h > 5:
                self._put(w, oy + 4, ox + 2, "Use: lock <id> from TRACKS", self.c(2))

    def _draw_weapons(
        self, w, missiles, h, ww, oy, ox, radar_status=None, magazine_status=None
    ):
        self._box(w, oy, ox, h, ww, f"WEAPONS ({len(missiles)} inflight)")
        if h < 3:
            return
        mag = magazine_status or {}
        if not mag and radar_status:
            if any(k in radar_status for k in ("ready", "total", "magazine", "rounds")):
                mag = radar_status
            elif isinstance(radar_status.get("magazine"), dict):
                mag = radar_status["magazine"]
        y = 1
        if mag and h > 3:
            ready = mag.get("ready", mag.get("rounds_ready", mag.get("available")))
            total = mag.get("total", mag.get("rounds_total", mag.get("capacity")))
            by_type = mag.get("by_type") or mag.get("types")
            if ready is not None or total is not None:
                if ready is not None and total is not None:
                    mag_line = f"MAG   : {ready}/{total} ready"
                elif ready is not None:
                    mag_line = f"MAG   : {ready} ready"
                else:
                    mag_line = f"MAG   : capacity {total}"
            elif isinstance(by_type, dict) and by_type:
                bits = [f"{k}:{v}" for k, v in list(by_type.items())[:4]]
                mag_line = "MAG   : " + " ".join(bits)
            else:
                mag_line = None
            if mag_line:
                self._put(w, oy + y, ox + 2, mag_line[: max(0, ww - 4)], self.c(3))
                y += 1
        if not missiles:
            self._put(w, oy + y, ox + 2, "Launchers READY", self.c(1))
            if h > y + 2:
                self._put(
                    w, oy + y + 1, ox + 2, "fire | salvo | missile list", self.c(2)
                )
            if h > y + 3:
                self._put(
                    w, oy + y + 2, ox + 2, "hawk | hawk-pip3 | erint", self.c(2)
                )
            return
        self._put(
            w,
            oy + y,
            ox + 2,
            "ID  TYPE      STATE    DST   M  GUIDE  GQ",
            self.c(3) | curses.A_UNDERLINE,
        )
        list_start = y + 1
        for i, m in enumerate(missiles[: max(0, h - 2 - list_start)]):
            mach = m["velocity_ms"] / 343.0
            gq = float(m.get("guidance_quality", 1.0) or 0.0)
            gq = max(0.0, min(1.0, gq))
            snr = m.get("seeker_snr_db", -99)
            snr_s = f"{snr:4.0f}" if snr > -90 else " n/a"
            row = (
                f"M{m['id']:<2} {m.get('variant', '')[:8]:<8} "
                f"{m['state']:<8} "
                f"{m['dist_to_tgt_m'] / 1000:>4.1f} "
                f"{mach:>3.1f} {m.get('guide_mode', ''):<6} "
                f"{gq * 100:3.0f}% {snr_s}"
            )
            sc = (
                self.c(6)
                if m["state"] in ("SARH", "PITBULL")
                else self.c(4)
                if m["state"] in ("DETONATED", "MISSED", "BLIND")
                else self.c(1)
            )
            self._put(w, oy + list_start + i, ox + 2, row[: max(0, ww - 4)], sc)

    def _draw_damage(self, w, dmg, h, ww, oy, ox, threat_status=None):
        state = dmg.get("state", "OPERATIONAL")
        sc = self.c(4) if state != "OPERATIONAL" else self.c(1)
        self._box(w, oy, ox, h, ww, "RADAR DAMAGE")
        if h < 3:
            return
        self._put(w, oy + 1, ox + 2, f"STATUS: {state}", sc | curses.A_BOLD)
        y = 2
        if state == "REPAIRING" and h > 3:
            t_left = dmg.get("repair_time_left_s", 0)
            bar_n = int(max(0.0, min(1.0, 1 - t_left / 60.0)) * 14)
            bar = "█" * bar_n + "░" * (14 - bar_n)
            self._put(
                w,
                oy + y,
                ox + 2,
                f"REPAIR [{bar}] {t_left:.0f}s  SILENT",
                self.c(6),
            )
            y += 1
        elif h > 3:
            hits = dmg.get("times_hit", 0)
            self._put(w, oy + y, ox + 2, f"Nominal  ARM hits:{hits}", self.c(1))
            y += 1
        threat = threat_status or {}
        if threat and h > y + 1:
            level = threat.get("level")
            closest = threat.get("closest_nm")
            arms_in = threat.get("arms_inbound")
            if level is not None or closest is not None or arms_in is not None:
                bits = []
                if level is not None:
                    bits.append(str(level))
                if closest is not None:
                    bits.append(f"{float(closest):.0f}NM")
                if arms_in is not None:
                    bits.append(f"ARMs:{int(arms_in)}")
                lvl_u = str(level or "").upper()
                t_attr = (
                    self.c(4)
                    if lvl_u in ("HIGH", "CRITICAL", "SEVERE", "RED")
                    else self.c(6)
                )
                self._put(
                    w,
                    oy + y,
                    ox + 2,
                    ("THREAT " + " ".join(bits))[: max(0, ww - 4)],
                    t_attr,
                )

    def _draw_log(self, w, h, ww, oy, ox):
        self._box(w, oy, ox, h, ww, "MESSAGES")
        if h < 3:
            return
        lines = self.messages[-(h - 2) :]
        for i, msg in enumerate(lines):
            self._put(w, oy + 1 + i, ox + 2, msg[: max(0, ww - 4)], self.c(3))

    def _draw_cmdline(self, w, lay, fcr_status=None):
        """Bottom 3 rows: suggestions | separator | CMD."""
        max_x = lay["max_x"]
        suggest_y = lay["suggest_y"]
        sep_y = lay["sep_y"]
        cmd_y = lay["cmd_y"]

        # Suggestion strip
        matches = self._match_suggestions(self.command_buffer)
        self._last_suggestions = matches
        if matches:
            # Highlight cycled selection
            idx = self._suggest_idx % len(matches) if matches else 0
            parts = []
            for i, (cmd, help_s) in enumerate(matches):
                if i == idx:
                    parts.append(f"[{cmd}]")
                else:
                    parts.append(cmd)
            line = "  ".join(parts)
            # Append help for selected if room
            sel_help = matches[idx][1]
            suffix = f"  — {sel_help}" if sel_help else ""
            self._put(
                w,
                suggest_y,
                0,
                (line + suffix)[:max_x],
                self.c(5),
            )
        else:
            q = 0.0
            if fcr_status:
                q = float(fcr_status.get("lock_quality", 0) or 0)
            tip = "Tab complete  ↑↓ cycle  |  radar (r)  lock <id>  fire  pwr  freq"
            if q >= 0.75:
                tip = "LOCK READY — f/fire   |  " + tip
            self._put(w, suggest_y, 0, tip[:max_x], self.c(2))

        # Separator
        try:
            w.hline(sep_y, 0, curses.ACS_HLINE, max_x)
        except curses.error:
            self._put(w, sep_y, 0, "─" * max_x, self.c(3))

        # Command line — full width, no bleed into panels above
        if self.mode == "radar":
            prompt = "RADAR  [←→ adjust  ↑↓ field  m MTI  Enter/Esc back]"
        else:
            prompt = f"CMD > {self.command_buffer}_"
        self._put(w, cmd_y, 0, prompt[:max_x], self.c(3) | curses.A_BOLD)

    def add_message(self, msg: str):
        self.messages.append(msg)
        if len(self.messages) > 200:
            self.messages = self.messages[-200:]

    # ── input ─────────────────────────────────────────────────────

    def _handle_radar_key(self, c: int) -> Optional[str]:
        """Radar modal keys → command strings for the sim. Never touches command_buffer."""
        n = len(self.RADAR_FIELDS)
        if c in (27, ord("q"), ord("Q"), curses.KEY_ENTER, 10, 13):
            self.mode = "console"
            return "radar_close"
        if c in (curses.KEY_UP, ord("k")):
            self._radar_sel = (self._radar_sel - 1) % n
            return None
        if c in (curses.KEY_DOWN, ord("j")):
            self._radar_sel = (self._radar_sel + 1) % n
            return None
        if c in (ord("m"), ord("M")):
            return "radar_mti_toggle"
        field = self.RADAR_FIELDS[self._radar_sel]
        if c in (curses.KEY_LEFT, ord("h")):
            if field == "power":
                return "radar_pwr_delta -0.5"
            if field == "freq":
                return "radar_freq_delta -0.1"
            if field == "mti":
                return "radar_mti_toggle"
            if field == "gain":
                return "radar_gain_delta -5"
            if field == "range":
                return "radar_range_delta -25"
        if c in (curses.KEY_RIGHT, ord("l")):
            if field == "power":
                return "radar_pwr_delta +0.5"
            if field == "freq":
                return "radar_freq_delta +0.1"
            if field == "mti":
                return "radar_mti_toggle"
            if field == "gain":
                return "radar_gain_delta +5"
            if field == "range":
                return "radar_range_delta +25"
        # +/- also adjust range when range selected, or power otherwise
        if c in (ord("+"), ord("=")):
            if field == "range":
                return "radar_range_delta +25"
            if field == "power":
                return "radar_pwr_delta +0.5"
            if field == "freq":
                return "radar_freq_delta +0.1"
            if field == "gain":
                return "radar_gain_delta +5"
            return "radar_range_delta +25"
        if c in (ord("-"), ord("_")):
            if field == "range":
                return "radar_range_delta -25"
            if field == "power":
                return "radar_pwr_delta -0.5"
            if field == "freq":
                return "radar_freq_delta -0.1"
            if field == "gain":
                return "radar_gain_delta -5"
            return "radar_range_delta -25"
        return None

    def handle_input(self) -> Optional[str]:
        if not self.stdscr:
            return None
        cmd_ready = None
        while True:
            c = self.stdscr.getch()
            if c == -1:
                break

            if self.mode == "radar":
                out = self._handle_radar_key(c)
                if out is not None:
                    return out
                continue

            if c in (curses.KEY_ENTER, 10, 13):
                cmd_ready = self.command_buffer
                self.command_buffer = ""
                self._suggest_idx = 0
                # Opening radar modal from typed command
                if cmd_ready.strip().lower() in ("radar", "r"):
                    self.mode = "radar"
                    self._radar_sel = 0
                    return "radar"  # sim may ignore; mode is already set
                break
            elif c in (curses.KEY_BACKSPACE, 127, 8):
                self.command_buffer = self.command_buffer[:-1]
                self._suggest_idx = 0
            elif c == 9:  # Tab — complete first/selected suggestion
                self._complete_first()
            elif c == curses.KEY_UP:
                matches = self._match_suggestions(self.command_buffer)
                if matches:
                    self._suggest_idx = (self._suggest_idx - 1) % len(matches)
            elif c == curses.KEY_DOWN:
                matches = self._match_suggestions(self.command_buffer)
                if matches:
                    self._suggest_idx = (self._suggest_idx + 1) % len(matches)
            elif c == 3:  # Ctrl+C
                return "quit"
            elif c == curses.KEY_RESIZE:
                continue
            # Hotkeys only when command line is empty
            elif not self.command_buffer and c in (ord("r"), ord("R")):
                self.mode = "radar"
                self._radar_sel = 0
                return "radar"
            elif not self.command_buffer and c in (ord("f"), ord("F")):
                return "fire"
            elif not self.command_buffer and c in (ord("u"), ord("U")):
                return "unlock"
            elif not self.command_buffer and c in (ord("s"), ord("S")):
                return "status"
            elif not self.command_buffer and c in (ord("?"),):
                return "help"
            elif not self.command_buffer and c in (ord("+"), ord("=")):
                return "+"
            elif not self.command_buffer and c in (ord("-"), ord("_")):
                return "-"
            elif not self.command_buffer and c in (ord("["),):
                return "zoomfine_in"
            elif not self.command_buffer and c in (ord("]"),):
                return "zoomfine_out"
            elif 32 <= c <= 126:
                self.command_buffer += chr(c)
                self._suggest_idx = 0
        return cmd_ready

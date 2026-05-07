"""
SAM Battery Operator Console - Curses TUI
Layout (minimum 120 x 38):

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
"""

import curses
import math
import time
from typing import Dict, List, Optional

from .ppi import PPIDisplay


class CursesTUI:
    MIN_W = 120
    MIN_H = 38

    def __init__(self, ppi: PPIDisplay):
        self.ppi = ppi
        self.stdscr = None
        self.has_colors = False
        self.command_buffer = ""
        self.messages: List[str] = []

    # ──────────────────────────────────────────────────────────
    def init_curses(self, stdscr):
        self.stdscr = stdscr
        try:
            curses.start_color()
            curses.use_default_colors()
            curses.init_pair(1, curses.COLOR_GREEN, -1)  # radar / ok
            curses.init_pair(2, curses.COLOR_GREEN, -1)  # dim radar
            curses.init_pair(3, curses.COLOR_WHITE, -1)  # text
            curses.init_pair(4, curses.COLOR_RED, -1)  # alert / danger
            curses.init_pair(5, curses.COLOR_CYAN, -1)  # range rings
            curses.init_pair(6, curses.COLOR_YELLOW, -1)  # missiles / warning
            curses.init_pair(7, curses.COLOR_BLUE, -1)  # weather
            curses.init_pair(8, curses.COLOR_MAGENTA, -1)  # chaff / jamming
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

    # ──────────────────────────────────────────────────────────
    def _box(self, win, y, x, h, w, title: str = ""):
        try:
            win.hline(y, x + 1, curses.ACS_HLINE, w - 2)
            win.hline(y + h - 1, x + 1, curses.ACS_HLINE, w - 2)
            win.vline(y + 1, x, curses.ACS_VLINE, h - 2)
            win.vline(y + 1, x + w - 1, curses.ACS_VLINE, h - 2)
            win.addch(y, x, curses.ACS_ULCORNER)
            win.addch(y, x + w - 1, curses.ACS_URCORNER)
            win.addch(y + h - 1, x, curses.ACS_LLCORNER)
            win.addch(y + h - 1, x + w - 1, curses.ACS_LRCORNER)
        except curses.error:
            pass
        if title:
            try:
                win.addstr(y, x + 2, f" {title} ", curses.A_BOLD | self.c(3))
            except curses.error:
                pass

    def _put(self, win, y, x, text, attr=0):
        try:
            win.addstr(y, x, text, attr)
        except curses.error:
            pass

    # ──────────────────────────────────────────────────────────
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
    ):
        if not self.stdscr:
            return
        max_y, max_x = self.stdscr.getmaxyx()

        if max_y < self.MIN_H or max_x < self.MIN_W:
            self.stdscr.erase()
            self._put(
                self.stdscr,
                0,
                0,
                f"Terminal too small: {max_x}x{max_y}. "
                f"Need min {self.MIN_W}x{self.MIN_H}.",
            )
            self.stdscr.refresh()
            return

        w = self.stdscr

        # ── Layout ────────────────────────────────────────────
        # PPI occupies the left column
        ppi_size = min(max_y - 2, (max_x - 46) // 2)
        if ppi_size % 2 == 0:
            ppi_size -= 1
        ppi_w = ppi_size * 2 + 4
        ppi_h = ppi_size + 2

        # Right column
        rx = ppi_w
        rw = max_x - ppi_w
        batt_h = 8  # battery status + track list
        fcr_h = 10  # FCR panel
        wpn_h = 8  # weapons panel
        dmg_h = 5  # damage panel
        log_h = max_y - batt_h - fcr_h - wpn_h - dmg_h - 2

        w.erase()

        # 1. PPI
        self._draw_ppi(
            w,
            ppi_size,
            ppi_w,
            ppi_h,
            0,
            0,
            fcr_status,
            missiles_data,
            weather_data,
            chaff_data,
            jamming_data,
            arms_data,
        )

        # 2. Battery status
        self._draw_battery(w, radar_status, time_utc, targets_data, batt_h, rw, 0, rx)

        # 3. FCR
        self._draw_fcr(w, fcr_status, fcr_h, rw, batt_h, rx)

        # 4. Weapons
        self._draw_weapons(w, missiles_data, wpn_h, rw, batt_h + fcr_h, rx)

        # 5. Damage
        self._draw_damage(w, damage_status, dmg_h, rw, batt_h + fcr_h + wpn_h, rx)

        # 6. Log
        self._draw_log(w, log_h, rw, batt_h + fcr_h + wpn_h + dmg_h, rx)

        # 7. Command line
        self._draw_cmdline(w, max_x, max_y)

        w.refresh()

    # ──────────────────────────────────────────────────────────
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
    ):
        self._box(w, oy, ox, height, width, "EARLY WARNING RADAR  PPI")
        self.ppi._clear_old_hits()

        cy = oy + height // 2
        cx = ox + width // 2
        ry = size // 2  # radius in rows
        rx = size // 2  # radius in cols (each col = 2 chars)

        # Range rings
        w.attron(self.c(5))
        for ring in range(1, self.ppi.num_range_rings + 1):
            rry = int((ring / self.ppi.num_range_rings) * ry)
            rrx = int((ring / self.ppi.num_range_rings) * rx) * 2
            for angle in range(0, 360, 4):
                rad = math.radians(angle)
                py = cy - int(rry * math.cos(rad))
                px = cx + int(rrx * math.sin(rad))
                if oy + 1 <= py < oy + height - 1 and ox + 1 <= px < ox + width - 1:
                    try:
                        w.addch(py, px, ".")
                    except:
                        pass
        # Cross hairs
        for i in range(1, ry + 1):
            for py, px in [
                (cy - i, cx),
                (cy + i, cx),
                (cy, cx - i * 2),
                (cy, cx + i * 2),
            ]:
                if oy + 1 <= py < oy + height - 1 and ox + 1 <= px < ox + width - 1:
                    try:
                        w.addch(py, px, ":")
                    except:
                        pass
        w.attroff(self.c(5))

        # ── Weather blobs ─────────────────────────────────────
        w.attron(self.c(7))
        for wx_cell in weather:
            rpct = (wx_cell["range_m"] / 1852.0) / self.ppi.range_scale_nm
            if rpct > 1.0:
                continue
            ar = math.radians(wx_cell["bearing_deg"])
            py = cy - int(rpct * ry * math.cos(ar))
            px = cx + int(rpct * rx * 2 * math.sin(ar))
            brad_y = max(
                1, int((wx_cell["radius_m"] / 1852.0) / self.ppi.range_scale_nm * ry)
            )
            brad_x = brad_y * 2
            char = "▒" if wx_cell["intensity"] > 20 else "░"
            for dy in range(-brad_y, brad_y + 1):
                for dx in range(-brad_x, brad_x + 1):
                    if (dy / max(brad_y, 1)) ** 2 + (dx / max(brad_x, 1)) ** 2 <= 1.0:
                        ty2 = py + dy
                        tx2 = px + dx
                        if (
                            oy + 1 <= ty2 < oy + height - 1
                            and ox + 1 <= tx2 < ox + width - 1
                        ):
                            try:
                                w.addch(ty2, tx2, char)
                            except:
                                pass
        w.attroff(self.c(7))

        # ── Jamming strobes (bearing lines, range unknown) ────
        w.attron(self.c(8) | curses.A_BOLD)
        for jm in jamming:
            ar = math.radians(jm["bearing_deg"])
            for r in range(1, ry + 1):
                py = cy - int(r * math.cos(ar))
                px = cx + int(r * 2 * math.sin(ar))
                if oy + 1 <= py < oy + height - 1 and ox + 1 <= px < ox + width - 1:
                    try:
                        w.addch(py, px, "|")
                    except:
                        pass
        w.attroff(self.c(8) | curses.A_BOLD)

        # ── Chaff clouds ──────────────────────────────────────
        w.attron(self.c(8))
        for ch in chaff:
            rpct = (ch["range_m"] / 1852.0) / self.ppi.range_scale_nm
            if rpct > 1.0:
                continue
            ar = math.radians(ch["bearing_deg"])
            py = cy - int(rpct * ry * math.cos(ar))
            px = cx + int(rpct * rx * 2 * math.sin(ar))
            if oy + 1 <= py < oy + height - 1 and ox + 1 <= px < ox + width - 1:
                try:
                    w.addch(py, px, "*")
                except:
                    pass
        w.attroff(self.c(8))

        # ── Sweep line ────────────────────────────────────────
        w.attron(self.c(1) | curses.A_BOLD)
        ar = math.radians(self.ppi.sweep_angle_deg)
        for r in range(1, ry + 1):
            py = cy - int(r * math.cos(ar))
            px = cx + int(r * 2 * math.sin(ar))
            if oy + 1 <= py < oy + height - 1 and ox + 1 <= px < ox + width - 1:
                try:
                    w.addch(py, px, "\\" if px % 2 == 0 else "/")
                except:
                    pass
        w.attroff(self.c(1) | curses.A_BOLD)

        # ── Target hits ───────────────────────────────────────
        now = time.time()
        locked_id = fcr_status.get("locked_target_id")
        for hit in self.ppi.hits:
            age = now - hit["timestamp"]
            if age > self.ppi.phosphor_persistence_sec:
                continue
            rpct = (hit["range_m"] / 1852.0) / self.ppi.range_scale_nm
            if rpct > 1.0:
                continue
            ar = math.radians(hit["bearing_deg"])
            py = cy - int(rpct * ry * math.cos(ar))
            px = cx + int(rpct * rx * 2 * math.sin(ar))
            if oy + 1 <= py < oy + height - 1 and ox + 1 <= px < ox + width - 1:
                is_locked = hit["target_id"] == locked_id
                if is_locked:
                    char = "X"
                    attr = self.c(4) | curses.A_BOLD | curses.A_BLINK
                else:
                    char = hit["brightness"]
                    attr = self.c(1) | curses.A_BOLD if age < 1.0 else self.c(2)
                try:
                    w.addch(py, px, char, attr)
                except:
                    pass

        # ── Missiles (yellow ^) ───────────────────────────────
        w.attron(self.c(6) | curses.A_BOLD)
        for m in missiles:
            rpct = (m["range_m"] / 1852.0) / self.ppi.range_scale_nm
            if rpct > 1.0:
                continue
            ar = math.radians(m["bearing_deg"])
            py = cy - int(rpct * ry * math.cos(ar))
            px = cx + int(rpct * rx * 2 * math.sin(ar))
            if oy + 1 <= py < oy + height - 1 and ox + 1 <= px < ox + width - 1:
                try:
                    w.addch(py, px, "^")
                except:
                    pass
        w.attroff(self.c(6) | curses.A_BOLD)

        # ── ARM threats (red !) ───────────────────────────────
        w.attron(self.c(4) | curses.A_BOLD | curses.A_BLINK)
        for arm in arms:
            rpct = (arm["range_m"] / 1852.0) / self.ppi.range_scale_nm
            if rpct > 1.0:
                continue
            ar = math.radians(arm["bearing_deg"])
            py = cy - int(rpct * ry * math.cos(ar))
            px = cx + int(rpct * rx * 2 * math.sin(ar))
            if oy + 1 <= py < oy + height - 1 and ox + 1 <= px < ox + width - 1:
                try:
                    w.addch(py, px, "!")
                except:
                    pass
        w.attroff(self.c(4) | curses.A_BOLD | curses.A_BLINK)

        # ── Bottom overlay ────────────────────────────────────
        mti_s = "ON" if self.ppi.mti_enabled else "OFF"
        status = (
            f" RNG:{self.ppi.range_scale_nm:.0f}NM "
            f"| AZI:{self.ppi.sweep_angle_deg:03.0f}° "
            f"| MTI:{mti_s} "
            f"| WX:{len(weather)} "
        )
        self._put(w, oy + height - 1, ox + 2, status, self.c(3))

    # ──────────────────────────────────────────────────────────
    def _draw_battery(self, w, status, time_utc, tracks, h, ww, oy, ox):
        self._box(w, oy, ox, h, ww, "BATTERY STATUS")
        self._put(
            w,
            oy + 1,
            ox + 2,
            f"UTC:{time_utc}  "
            f"EW FREQ:{status['freq_ghz']:.2f}GHz  "
            f"PWR:{status['power_mw']:.1f}MW  "
            f"PRF:{status['prf_hz']:.0f}Hz",
            self.c(3),
        )
        hdr = "ID   TYPE       RNG   BRG   FL   SNR  EW"
        self._put(w, oy + 2, ox + 2, hdr, self.c(3) | curses.A_UNDERLINE)
        for i, t in enumerate(sorted(tracks, key=lambda x: x["range_nm"])[: h - 4]):
            ew = ""
            if t.get("jamming"):
                ew += "J"
            if t.get("chaff"):
                ew += "C"
            row = (
                f"{t['target_id']:<4} {t['aircraft_type']:<9} "
                f"{t['range_nm']:>4.0f}  {t['bearing_deg']:>03.0f}° "
                f"{int(t['altitude_ft'] / 100):>4} "
                f"{t['snr_db']:>4.0f} {ew}"
            )
            attr = self.c(1) if t.get("is_stealth") else self.c(3)
            self._put(w, oy + 3 + i, ox + 2, row[: ww - 4], attr)

    # ──────────────────────────────────────────────────────────
    def _draw_fcr(self, w, fcr, h, ww, oy, ox):
        state = fcr.get("state", "STANDBY")
        sc = (
            self.c(4)
            if state == "TRACKING"
            else self.c(6)
            if state == "ACQUIRING"
            else self.c(2)
        )
        self._box(w, oy, ox, h, ww, "FIRE CONTROL RADAR  (FCR)")
        self._put(w, oy + 1, ox + 2, f"STATE : {state}", sc | curses.A_BOLD)

        if state in ("TRACKING", "ACQUIRING"):
            q = fcr.get("lock_quality", 0)
            bar_filled = int(q * 18)
            bar = "█" * bar_filled + "░" * (18 - bar_filled)
            self._put(
                w,
                oy + 2,
                ox + 2,
                f"QUAL  : [{bar}] {fcr.get('lock_snr_db', 0):.1f}dB",
                self.c(3),
            )
            tid = fcr.get("locked_target_id", "?")
            ttype = fcr.get("target_type", "?")
            self._put(w, oy + 3, ox + 2, f"TARGET: ID={tid} ({ttype})", self.c(3))
            self._put(
                w,
                oy + 4,
                ox + 2,
                f"RNG   : {fcr.get('target_range_nm', 0):.1f} NM",
                self.c(3),
            )
            self._put(
                w,
                oy + 5,
                ox + 2,
                f"BRG/EL: {fcr.get('target_az_deg', 0):.1f}° / "
                f"{fcr.get('target_el_deg', 0):.1f}°",
                self.c(3),
            )
            self._put(
                w,
                oy + 6,
                ox + 2,
                f"SPD   : {fcr.get('target_speed_ktas', 0):.0f} KTAS  "
                f"FL: {int(fcr.get('target_alt_ft', 0) / 100)}",
                self.c(3),
            )
            notch = fcr.get("in_notch", False)
            if notch:
                self._put(
                    w,
                    oy + 7,
                    ox + 2,
                    "WARNING: TARGET IN DOPPLER NOTCH",
                    self.c(4) | curses.A_BOLD,
                )
        else:
            self._put(
                w,
                oy + 3,
                ox + 2,
                f"AZ: {fcr.get('current_az_deg', 0):.1f}°  "
                f"EL: {fcr.get('current_el_deg', 0):.1f}°  "
                f"SLEW: {120:.0f}°/s",
                self.c(2),
            )
            self._put(w, oy + 5, ox + 2, "NO TARGET DESIGNATED", self.c(2))
            self._put(w, oy + 6, ox + 2, "Use: lock <track_id>", self.c(2))

    # ──────────────────────────────────────────────────────────
    def _draw_weapons(self, w, missiles, h, ww, oy, ox):
        self._box(w, oy, ox, h, ww, f"WEAPONS  ({len(missiles)} IN FLIGHT)")
        if not missiles:
            self._put(w, oy + 2, ox + 2, "LAUNCHERS READY", self.c(1))
            self._put(w, oy + 3, ox + 2, "Use: fire [type] | salvo [type]", self.c(2))
            self._put(w, oy + 4, ox + 2, "Types: hawk hawk-pip3 erint", self.c(2))
        else:
            hdr = "MSL TYPE       STATE    DIST_TGT  MACH  SNR  GUIDE"
            self._put(w, oy + 1, ox + 2, hdr, self.c(3) | curses.A_UNDERLINE)
            for i, m in enumerate(missiles[: h - 3]):
                mach = m["velocity_ms"] / 343.0
                state = m["state"]
                snr_s = (
                    f"{m['seeker_snr_db']:>5.1f}dB"
                    if m["seeker_snr_db"] > -90
                    else "  N/A "
                )
                sc = (
                    self.c(6)
                    if state == "BOOST"
                    else self.c(4)
                    if state in ("DETONATED", "MISSED", "BLIND")
                    else self.c(1)
                )
                row = (
                    f"M{m['id']:<3} {m.get('variant', ''):<10} {state:<8} "
                    f"{m['dist_to_tgt_m'] / 1000:>5.1f}km  "
                    f"M{mach:<4.1f} {snr_s}  {m['guide_mode']}"
                )
                self._put(w, oy + 2 + i, ox + 2, row[: ww - 4], sc)

    # ──────────────────────────────────────────────────────────
    def _draw_damage(self, w, dmg, h, ww, oy, ox):
        state = dmg.get("state", "OPERATIONAL")
        sc = self.c(4) if state != "OPERATIONAL" else self.c(1)
        self._box(w, oy, ox, h, ww, "RADAR DAMAGE STATUS")
        self._put(w, oy + 1, ox + 2, f"STATUS: {state}", sc | curses.A_BOLD)
        if state == "REPAIRING":
            t_left = dmg.get("repair_time_left_s", 0)
            bar_n = int((1 - t_left / 60.0) * 18)
            bar = "█" * bar_n + "░" * (18 - bar_n)
            self._put(
                w, oy + 2, ox + 2, f"REPAIR: [{bar}] {t_left:.0f}s remaining", self.c(6)
            )
            self._put(w, oy + 3, ox + 2, "RADAR OFFLINE - SILENT RUNNING", self.c(4))
        elif state == "OPERATIONAL":
            self._put(
                w, oy + 2, ox + 2, "All systems nominal. ARM threat: LOW", self.c(1)
            )

    # ──────────────────────────────────────────────────────────
    def _draw_log(self, w, h, ww, oy, ox):
        self._box(w, oy, ox, h, ww, "MESSAGES")
        lines = self.messages[-(h - 2) :]
        for i, msg in enumerate(lines):
            self._put(w, oy + 1 + i, ox + 2, msg[: ww - 4], self.c(3))

    # ──────────────────────────────────────────────────────────
    def _draw_cmdline(self, w, max_x, max_y):
        try:
            w.addstr(max_y - 2, 0, "=" * max_x, self.c(3))
        except curses.error:
            pass
        self._put(
            w, max_y - 1, 0, f"CMD > {self.command_buffer}_", self.c(3) | curses.A_BOLD
        )
        if self.command_buffer.startswith("/"):
            hint = "/ help | / fire [missile] | / missile list | / missile select <type>"
            self._put(w, max_y - 2, 2, hint[: max_x - 4], self.c(2))

    # ──────────────────────────────────────────────────────────
    def add_message(self, msg: str):
        self.messages.append(msg)
        if len(self.messages) > 200:
            self.messages = self.messages[-200:]

    def handle_input(self) -> Optional[str]:
        if not self.stdscr:
            return None
        cmd_ready = None
        while True:
            c = self.stdscr.getch()
            if c == -1:
                break
            if c in (curses.KEY_ENTER, 10, 13):
                cmd_ready = self.command_buffer
                self.command_buffer = ""
                break
            elif c in (curses.KEY_BACKSPACE, 127, 8):
                self.command_buffer = self.command_buffer[:-1]
            elif c == 3:
                return "quit"
            elif 32 <= c <= 126:
                self.command_buffer += chr(c)
        return cmd_ready

"""Live map with pygame. Keys: SPACE pause, +/- speed, ESC quit."""

from __future__ import annotations

import os

import pygame

from .world import Cell

CELL = 20
PANEL = 420
COLORS = {
    Cell.EMPTY: (226, 222, 210),
    Cell.BUILDING: (92, 96, 110),
    Cell.FIRE: (232, 92, 40),
    Cell.BASE: (70, 140, 220),
}
DRONE_COLORS = [(40, 110, 230), (150, 60, 200), (20, 160, 140), (220, 150, 20), (200, 50, 110), (90, 90, 90)]
BG, INK, QUIET = (24, 26, 32), (235, 235, 235), (150, 155, 165)


class Viewer:
    def __init__(self, world, fps: int = 12, headless: bool = False, title: str = "Drone rescue"):
        if headless:
            os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
        pygame.init()
        self.world = world
        n = world.cfg.size
        self.w, self.h = n * CELL + PANEL, max(n * CELL, 640)
        self.screen = pygame.display.set_mode((self.w, self.h))
        pygame.display.set_caption(title)
        self.font = pygame.font.SysFont("dejavusans,arial", 14)
        self.small = pygame.font.SysFont("dejavusansmono,consolas,monospace", 11)
        self.big = pygame.font.SysFont("dejavusans,arial", 18, bold=True)
        self.clock = pygame.time.Clock()
        self.fps = fps
        self.paused = False
        self.headless = headless

    # called by Mission.run after every step; return False to stop
    def __call__(self, mission) -> bool:
        while True:
            for ev in pygame.event.get():
                if ev.type == pygame.QUIT or (ev.type == pygame.KEYDOWN and ev.key == pygame.K_ESCAPE):
                    return False
                if ev.type == pygame.KEYDOWN:
                    if ev.key == pygame.K_SPACE:
                        self.paused = not self.paused
                    elif ev.key in (pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS):
                        self.fps = min(120, self.fps * 2)
                    elif ev.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                        self.fps = max(1, self.fps // 2)
            self.draw(mission)
            if not self.headless:
                self.clock.tick(self.fps)
            if not self.paused:
                return True

    def idle(self, mission) -> bool:
        """Called ~10 times a second while agents think: keep the window responsive."""
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT or (ev.type == pygame.KEYDOWN and ev.key == pygame.K_ESCAPE):
                return False
            if ev.type == pygame.KEYDOWN and ev.key == pygame.K_SPACE:
                self.paused = not self.paused
        self.draw(mission)
        return True

    def draw(self, mission) -> None:
        w, s = self.world, self.screen
        n = w.cfg.size
        s.fill(BG)
        fog = pygame.Surface((CELL, CELL), pygame.SRCALPHA)
        fog.fill((10, 12, 18, 170))
        for y in range(n):
            for x in range(n):
                r = pygame.Rect(x * CELL, y * CELL, CELL, CELL)
                pygame.draw.rect(s, COLORS[w.cell((x, y))], r)
                if w.known[y][x] == Cell.UNKNOWN:
                    s.blit(fog, r)
        # sectors assigned to drones
        for d in w.drones:
            if d.alive and d.area:
                x0, y0, x1, y1 = d.area
                rect = pygame.Rect(x0 * CELL + 2, y0 * CELL + 2, (x1 - x0 + 1) * CELL - 4, (y1 - y0 + 1) * CELL - 4)
                pygame.draw.rect(s, DRONE_COLORS[d.id % 6], rect, 2, border_radius=6)
        # victims: hollow = not found yet (the viewer sees them, the drones do not), filled green = found
        for v in w.victims:
            c = (v.pos[0] * CELL + CELL // 2, v.pos[1] * CELL + CELL // 2)
            if v.found:
                pygame.draw.circle(s, (40, 190, 90), c, 7)
            else:
                pygame.draw.circle(s, (220, 40, 40), c, 6, 2)
        # drones, paths, view
        for d in w.drones:
            col = DRONE_COLORS[d.id % 6]
            cx, cy = d.pos[0] * CELL + CELL // 2, d.pos[1] * CELL + CELL // 2
            if d.alive and d.path:
                pts = [(cx, cy)] + [(p[0] * CELL + CELL // 2, p[1] * CELL + CELL // 2) for p in d.path]
                pygame.draw.lines(s, col, False, pts, 2)
            if d.alive:
                pygame.draw.circle(s, col, (cx, cy), (w.cfg.view_radius + 0.5) * CELL, 1)
                pygame.draw.circle(s, col, (cx, cy), 8)
                pygame.draw.circle(s, (255, 255, 255), (cx, cy), 8, 2)
                s.blit(self.small.render(str(d.id), True, (255, 255, 255)), (cx - 3, cy - 7))
            else:
                pygame.draw.line(s, col, (cx - 7, cy - 7), (cx + 7, cy + 7), 3)
                pygame.draw.line(s, col, (cx - 7, cy + 7), (cx + 7, cy - 7), 3)
        self._panel(mission)
        pygame.display.flip()

    def _panel(self, mission) -> None:
        w, s = self.world, self.screen
        x = w.cfg.size * CELL + 16
        y = 14
        m = w.metrics()
        s.blit(self.big.render("Drone rescue team", True, INK), (x, y)); y += 28
        lines = [
            f"model: {mission.llm.describe()}",
            f"step {m['steps']} / {w.cfg.max_steps}    time {int(mission.elapsed()) // 60}:{int(mission.elapsed()) % 60:02d}"
            f"    {'PAUSED' if self.paused else ''}",
            f"victims found: {m['victims_found']} / {m['victims_total']}",
            f"explored: {m['explored']:.0%}    drones lost: {m['drones_lost']}",
            f"LLM calls: {mission.llm.stats.calls}   (rule fallbacks: {sum(a.used_fallback for a in mission.drones) + mission.commander.used_fallback})",
            f"safety blocks: {mission.safety.blocked}   forced home: {mission.safety.forced_returns}",
        ]
        for line in lines:
            s.blit(self.font.render(line, True, INK), (x, y)); y += 19
        if mission.thinking:
            dots = "." * (pygame.time.get_ticks() // 400 % 4)
            s.blit(self.font.render(f"thinking: {mission.thinking}{dots}", True, (250, 200, 90)), (x, y))
        y += 19
        y += 8
        for d in w.drones:
            col = DRONE_COLORS[d.id % 6]
            pygame.draw.circle(s, col, (x + 6, y + 8), 6)
            status = d.lost_reason if not d.alive else f"{d.mode:<9} {d.battery:5.1f}%"
            s.blit(self.font.render(f"drone {d.id}: {status}", True, INK), (x + 18, y)); y += 17
            pygame.draw.rect(s, (60, 64, 74), (x + 18, y, 200, 5))
            pygame.draw.rect(s, col, (x + 18, y, int(2 * max(d.battery, 0)), 5)); y += 9
            if d.note:
                s.blit(self.small.render(d.note[:52], True, QUIET), (x + 18, y)); y += 15
        y += 8
        s.blit(self.font.render("log", True, QUIET), (x, y)); y += 18
        for line in mission.text_log[-((self.h - y) // 14):]:
            s.blit(self.small.render(line.strip()[:64], True, QUIET), (x, y)); y += 14

    def save(self, path: str) -> None:
        pygame.image.save(self.screen, path)

    def close(self) -> None:
        pygame.quit()

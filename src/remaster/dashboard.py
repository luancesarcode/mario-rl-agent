"""Desktop view for the Remastered game and its PPO telemetry.

The chrome stays on a graphite ramp so the game is the only colourful
surface. One coin-gold accent marks the agent's decision: Mario on the scene
map, the path through the network to the chosen action, and that action's bar.
"""

from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import math
import os
import time
import tkinter as tk

from PIL import Image, ImageDraw, ImageFont, ImageTk

from .env import WINDOWS

if WINDOWS:
    from ctypes import WinDLL, wintypes
else:
    from Xlib import X, display, error


# Graphite ramp, dark.
BACKGROUND = "#141415"
CARD = "#19191B"
RAISED = "#232325"
WELL = "#0F0F10"
LINE = "#2A2A2C"        # primary text at 8% on the card
TEXT = "#EDEDED"
SECONDARY = "#A1A1A6"
MUTED = "#85858B"
ACCENT = "#E8B04A"      # coin gold, the agent's decision
DANGER = "#E5484D"
# Scene map keeps its own high-contrast palette so tiles read at a glance.
GRID_COLORS = ("#F8F9FC", "#994D32", "#EF504A", "#426CF0")  # empty, terrain, enemy, Mario
GRID_LINE = "#5D6878"
CROP = "#E64AC6"
ACTIONS = ("Parar", "Direita", "Direita + pulo", "Correr + pulo", "Correr", "Esquerda")


def rgb(color):
    return tuple(int(color[index:index + 2], 16) for index in (1, 3, 5))


def mix(start, finish, amount):
    return tuple(round(a + (b - a) * amount) for a, b in zip(rgb(start), rgb(finish)))


def number(value, digits=0):
    """Brazilian number format: 3.136 and 17,3."""
    text = f"{value:,.{digits}f}"
    return text.replace(",", " ").replace(".", ",").replace(" ", ".")


@lru_cache
def label_font(size, bold, mono=False):
    if mono:
        names = (("NotoSansMono-Medium.ttf", "DejaVuSansMono-Bold.ttf") if bold
                 else ("NotoSansMono-Regular.ttf", "DejaVuSansMono.ttf"))
    else:
        names = (("FiraSans-Medium.ttf", "NotoSans-Medium.ttf", "DejaVuSans-Bold.ttf") if bold
                 else ("FiraSans-Regular.ttf", "NotoSans-Regular.ttf", "DejaVuSans.ttf"))
    if WINDOWS:
        windows_font = ("consolab.ttf" if bold else "consola.ttf") if mono else (
            "segoeuib.ttf" if bold else "segoeui.ttf")
        names = (windows_font, *names)
    for name in names:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


class Dashboard:
    def __init__(self, mode, algo="ppo", stage="1-1"):
        self.mode = mode
        self.stage = self.shown_stage = stage
        self.algo = algo
        self.latest = None
        self.rendered = None
        self.network_image = None
        self.network_drawn = (0., None)
        self.slots = []
        self.slot_index = 0
        self.label_cache = {}
        self.pending_process = None
        self.pending_window = None
        self.withdrawing_game = None
        self.game = None
        self.layout_images = []
        self.root = tk.Tk()
        self.root.title(f"Mario RL Agent · Mundo {stage}")
        self.root.configure(bg=BACKGROUND)
        self.root.minsize(500, 338)
        self.scale = min(1.0, self.root.winfo_screenwidth() / 1024,
                         (self.root.winfo_screenheight() - 70) / 676)
        # MARIO_RL_ESCALA abre o painel maior (ex.: 1.45 para gravar vídeo). O jogo nasce no
        # tamanho do painel; aumentar a janela depois deixa a fase aberta com borda preta.
        if os.environ.get("MARIO_RL_ESCALA"):
            self.scale = float(os.environ["MARIO_RL_ESCALA"])
        self.canvas = tk.Canvas(self.root, width=self.px(1000), height=self.px(676),
                                bg=BACKGROUND, highlightthickness=0)
        self.canvas.place(relx=.5, rely=.5, anchor="center")
        self.root.geometry(f"{self.px(1000)}x{self.px(676)}")
        self.maximized = False
        self.pending_layout = None
        # Keep the original 256:240 aspect ratio at every dashboard size.
        unit = max(1, round(32 * self.scale))
        width, height = 16 * unit, 15 * unit
        game = tk.Frame(self.canvas, width=width, height=height, bg=WELL)
        self.game_frame = game
        self.draw_layout(width)
        self.canvas.create_window(self.px(464), self.px(72), anchor="nw", window=game)
        self.label(40, 128, f"Abrindo o Mundo {self.stage}…", 12, MUTED, tag="startup")
        self.root.update_idletasks()
        self.game_window = (game.winfo_id(), width, height)
        if WINDOWS:
            self.set_window_pos = WinDLL("user32").SetWindowPos
            self.set_window_pos.argtypes = (
                wintypes.HWND, wintypes.HWND, wintypes.INT, wintypes.INT,
                wintypes.INT, wintypes.INT, wintypes.UINT,
            )
            self.set_window_pos.restype = wintypes.BOOL
        else:
            self.x11 = display.Display(self.root.winfo_screen() or None)
            self.host = self.x11.create_resource_object("window", self.game_window[0])
            self.pid_property = self.x11.intern_atom("_NET_WM_PID")
            self.client_list = self.x11.intern_atom("_NET_CLIENT_LIST")
            self.motif_hints = self.x11.intern_atom("_MOTIF_WM_HINTS")
            # The game can request desktop coordinates while entering a scene.
            # Keep those requests under the control of the embedded window's host.
            self.host.change_attributes(event_mask=X.SubstructureRedirectMask)
            self.x11.sync()
            if self.mode == "jogar":
                self.root.bind("<FocusIn>", self.restore_game_focus)
        self.root.bind("<Configure>", self.schedule_layout)
        self.root.bind("<F11>", self.toggle_maximized)
        self.canvas.tag_bind("maximize", "<Button-1>", self.toggle_maximized)
        self.canvas.tag_bind("maximize", "<Enter>", lambda _: self.canvas.config(cursor="hand2"))
        self.canvas.tag_bind("maximize", "<Leave>", lambda _: self.canvas.config(cursor=""))

    def toggle_maximized(self, _event=None):
        self.maximized = not self.maximized
        if WINDOWS:
            self.root.state("zoomed" if self.maximized else "normal")
        else:
            self.root.attributes("-zoomed", self.maximized)

    def schedule_layout(self, event):
        if event.widget is not self.root:
            return
        if self.pending_layout is not None:
            self.root.after_cancel(self.pending_layout)
        self.pending_layout = self.root.after(120, self.fit_to_window)

    def fit_to_window(self):
        self.pending_layout = None
        width, height = self.root.winfo_width(), self.root.winfo_height()
        scale = min(width / 1000, height / 676)
        self.maximized = (self.root.state() == "zoomed" if WINDOWS
                          else bool(int(self.root.attributes("-zoomed"))))
        if abs(scale - self.scale) < .01:
            self.draw_maximize()
            if WINDOWS and self.game is not None:
                self.align_game()
            return
        self.scale = scale
        unit = max(1, round(32 * scale))
        game_width, game_height = 16 * unit, 15 * unit
        self.canvas.delete("all")
        self.layout_images.clear()
        self.slots.clear()
        self.label_cache.clear()
        self.network_drawn = (0., None)
        self.canvas.config(width=self.px(1000), height=self.px(676))
        self.game_frame.config(width=game_width, height=game_height)
        self.draw_layout(game_width)
        self.canvas.create_window(self.px(464), self.px(72), anchor="nw", window=self.game_frame)
        self.game_window = (self.game_window[0], game_width, game_height)
        if self.game is not None:
            if WINDOWS:
                self.root.after_idle(self.align_game)
            else:
                self.align_game()
        if self.rendered is not None:
            self.draw_telemetry(self.rendered)
        else:
            self.label(40, 128, f"Abrindo o Mundo {self.stage}…", 12, MUTED, tag="startup")

    def draw_maximize(self):
        # Quiet secondary button: raised surface, hairline, label and keycap.
        self.canvas.delete("maximize")
        x, y, width, height = 852, 16, 124, 28
        self.canvas.create_rectangle(self.px(x), self.px(y), self.px(x + width), self.px(y + height),
                                     fill=RAISED, outline=LINE, tags="maximize")
        self.label(x + 12, y + 8, "Restaurar" if self.maximized else "Maximizar", 12, TEXT,
                   tag="maximize")
        self.canvas.create_rectangle(self.px(x + width - 40), self.px(y + 6), self.px(x + width - 8),
                                     self.px(y + height - 6), fill=CARD, outline=LINE, tags="maximize")
        self.label(x + width - 24, y + 9, "F11", 10, SECONDARY, tag="maximize", anchor="n", mono=True)

    def px(self, value):
        return round(self.scale * value)

    def rect(self, x, y, width, height, color, tag="layout"):
        coords = (self.px(x), self.px(y), self.px(x + width), self.px(y + height))
        if tag == "telemetry":
            self.place("rectangle", coords, fill=color)
        else:
            self.canvas.create_rectangle(*coords, fill=color, outline="", tags=tag)

    def place(self, kind, coords, **options):
        """Reuse the canvas item at this draw position, updating it only on change."""
        index = self.slot_index
        self.slot_index += 1
        key = (kind, coords, tuple(sorted(options.items())))
        if index < len(self.slots):
            item, old_kind, old_key = self.slots[index]
            if old_key == key:
                return
            if old_kind == kind:
                self.canvas.coords(item, *coords)
                self.canvas.itemconfigure(item, **options)
                self.slots[index] = (item, kind, key)
                return
            self.canvas.delete(item)
        if kind == "image":
            item = self.canvas.create_image(*coords, tags="telemetry", **options)
        else:
            item = self.canvas.create_rectangle(*coords, outline="", tags="telemetry", **options)
        if index < len(self.slots):
            self.slots[index] = (item, kind, key)
        else:
            self.slots.append((item, kind, key))

    def finish_frame(self):
        for item, _, _ in self.slots[self.slot_index:]:
            self.canvas.delete(item)
        del self.slots[self.slot_index:]

    def cap_middle(self, y, size):
        """Vertical centre of a label's capitals, in layout units."""
        _, top, _, bottom = label_font(max(1, self.px(size)), False).getbbox("H")
        return y + (bottom - top) / 2 / self.scale

    def swatch(self, x, y, width, height, color, size=12):
        # Legend marks sit on the centre line of the label they belong to.
        self.rect(x, self.cap_middle(y, size) - height / 2, width, height, color)

    def card(self, x, y, width, height, radius=12):
        # A smoothed polygon with doubled corner points gives Tk a rounded rectangle.
        x0, y0, x1, y1 = self.px(x), self.px(y), self.px(x + width), self.px(y + height)
        r = self.px(radius)
        points = (x0 + r, y0, x1 - r, y0, x1, y0, x1, y0 + r, x1, y1 - r, x1, y1,
                  x1 - r, y1, x0 + r, y1, x0, y1, x0, y1 - r, x0, y0 + r, x0, y0)
        self.canvas.create_polygon(points, smooth=True, fill=CARD, outline=LINE, tags="layout")

    def label(self, x, y, text, size=13, color=TEXT, bold=False,
              tag="layout", anchor="nw", mono=False):
        key = (text, self.px(size), color, bold, mono)
        cached = self.label_cache.get(key)
        if cached is None:
            font = label_font(max(1, self.px(size)), bold, mono)
            left, ink_top, right, _ = font.getbbox(text)
            ascent, descent = font.getmetrics()
            # y is the cap height, so labels in a row line up whatever their letters;
            # accents above the caps still fit because the image starts at the ink top.
            cap_top = font.getbbox("H")[1]
            top = min(ink_top, cap_top)
            rendered = Image.new("RGBA", (right - left + 1, ascent + descent - top))
            ImageDraw.Draw(rendered).text((-left, -top), text, font=font, fill=color)
            cached = (ImageTk.PhotoImage(rendered, master=self.root), cap_top - top)
            if len(self.label_cache) > 3000:
                self.label_cache.clear()
            self.label_cache[key] = cached
        photo, offset = cached
        coords = (self.px(x), self.px(y) - offset)
        if tag == "telemetry":
            self.place("image", coords, image=photo, anchor=anchor)
            return
        self.layout_images.append(photo)
        self.canvas.create_image(*coords, image=photo, anchor=anchor, tags=tag)

    def draw_layout(self, game_width):
        self.label(24, 20, "Mario RL Agent", 18, bold=True)
        self.draw_maximize()
        self.rect(24, 56, 952, 1, LINE)

        self.card(24, 72, 420, 244)
        self.label(40, 88, "Visão do agente", 15, bold=True)
        self.rect(40, 120, 177, 166, GRID_LINE)
        for x, y, name, color in ((232, 120, "Mario", GRID_COLORS[3]),
                                  (324, 120, "Inimigo", GRID_COLORS[2]),
                                  (232, 140, "Terreno", GRID_COLORS[1]),
                                  (324, 140, "Recorte da CNN", CROP)):
            self.swatch(x, y, 8, 8, color)
            self.label(x + 14, y, name, 12, SECONDARY)
        self.rect(232, 164, 196, 1, LINE)
        for x, y, name in ((232, 176, "Episódio"), (332, 176, "Decisões"),
                           (232, 216, "Distância"), (332, 216, "Máxima"),
                           (232, 256, "Retorno")):
            self.label(x, y, name, 12, MUTED)

        self.card(24, 332, 420, 324)
        self.label(40, 348, "Rede neural", 15, bold=True)
        self.rect(40, 616, 388, 1, LINE)
        self.swatch(40, 628, 16, 2, SECONDARY)
        self.label(64, 628, "Peso", 12, MUTED)
        self.swatch(108, 628, 16, 2, ACCENT)
        self.label(132, 628, "Caminho da decisão", 12, MUTED)
        self.label(428, 628, "Brilho do nó: ativação", 12, MUTED, anchor="ne")

        self.card(464, 568, game_width / self.scale, 88)
        # O DQN não tem política estocástica: as barras mostram softmax dos valores Q.
        title = "Preferência das ações (softmax de Q)" if self.algo == "dqn" else "Probabilidade das ações"
        self.label(480, 580, title, 13, SECONDARY)

    def publish(self, grid, action, probabilities, diagram, metrics):
        self.latest = (grid, action, probabilities, diagram, metrics)

    def publish_metrics(self, metrics):
        if self.latest is not None:
            self.latest = (*self.latest[:-1], metrics)

    def expect_game(self, episode, pid):
        self.pending_process = (episode, pid)

    def attach_game(self, episode, window_id):
        # X11 can assign the old window ID to the next game process.
        self.pending_window = (episode, window_id)

    def find_game_window(self, pid):
        # Godot sets both properties during X11 window creation, before its
        # socket handshake. The transient parent identifies the game window.
        for window in self.x11.screen().root.query_tree().children:
            try:
                if window.get_wm_transient_for() != self.host:
                    continue
                prop = window.get_full_property(self.pid_property, X.AnyPropertyType)
                if prop is not None and len(prop.value) and prop.value[0] == pid:
                    return window.id
            except error.BadWindow:
                continue
        return None

    def embed_game(self, window_id, map_now):
        game = self.x11.create_resource_object("window", window_id)
        try:
            mapped = game.get_attributes().map_state != X.IsUnmapped
        except error.BadWindow:
            return False
        ignore = error.CatchError(error.BadWindow)
        game.change_attributes(event_mask=X.PropertyChangeMask, onerror=ignore)
        self.suppress_game_decorations(game)
        listed = self.x11.screen().root.get_full_property(self.client_list, X.AnyPropertyType)
        managed = listed is not None and window_id in listed.value
        withdrawing = self.withdrawing_game
        if withdrawing is not None and withdrawing[0] == window_id:
            if managed and time.monotonic() < withdrawing[1]:
                return False
            self.withdrawing_game = None
            map_now = True
        elif managed:
            game.unmap(onerror=ignore)
            self.x11.flush()
            self.withdrawing_game = (window_id, time.monotonic() + 1.)
            return False

        self.game = game
        # Withdraw the top-level window so the window manager drops its frame.
        # The host intercepts later configure requests once the game is inside.
        if mapped:
            game.unmap(onerror=ignore)
        game.reparent(self.host, 0, 0, onerror=ignore)
        self.align_game()
        if map_now or mapped:
            game.map(onerror=ignore)
        self.x11.flush()
        if self.mode == "jogar" and self.root.focus_displayof() is not None:
            self.focus_game()
        return True

    def suppress_game_decorations(self, game):
        # The dashboard supplies the only title bar. Godot can also rewrite
        # its window decorations when it applies the game's video settings.
        try:
            current = game.get_full_property(self.motif_hints, X.AnyPropertyType)
        except error.BadWindow:
            return
        if current is not None and len(current.value) >= 3:
            if current.value[0] & 2 and current.value[2] == 0:
                return
        game.change_property(self.motif_hints, self.motif_hints, 32, [2, 0, 0, 0, 0],
                             onerror=error.CatchError(error.BadWindow))
        self.x11.flush()

    def restore_game_focus(self, event):
        if event.widget is self.root and self.game is not None:
            self.focus_game()

    def focus_game(self):
        ignore = error.CatchError(error.BadWindow, error.BadMatch)
        self.game.set_input_focus(X.RevertToParent, X.CurrentTime, onerror=ignore)
        self.x11.flush()

    def align_game(self):
        _, width, height = self.game_window
        if WINDOWS:
            # Godot uses an owned pop-up on Windows, positioned in screen coordinates.
            flags = 0x0004 | 0x0010 | 0x4000  # NOZORDER | NOACTIVATE | ASYNCWINDOWPOS
            self.set_window_pos(self.game, None, self.game_frame.winfo_rootx(),
                                self.game_frame.winfo_rooty(), width, height, flags)
        else:
            self.game.configure(x=0, y=0, width=width, height=height,
                                onerror=error.CatchError(error.BadWindow))
            self.x11.flush()

    def handle_game_events(self):
        while self.x11.pending_events():
            event = self.x11.next_event()
            if self.game is None or getattr(event, "window", None) != self.game:
                continue
            if event.type == X.ConfigureRequest:
                self.align_game()
            elif event.type == X.PropertyNotify and event.atom == self.motif_hints:
                self.suppress_game_decorations(self.game)
            elif event.type == X.MapRequest:
                self.game.map(onerror=error.CatchError(error.BadWindow))
                self.x11.flush()
                if self.mode == "jogar" and self.root.focus_displayof() is not None:
                    self.focus_game()

    def draw_grid(self, cells):
        grid = Image.new("RGB", (177, 166), GRID_LINE)
        draw = ImageDraw.Draw(grid)
        for index, value in enumerate(cells):
            x, y = index % 16 * 11, index // 16 * 11
            draw.rectangle((x + 1, y + 1, x + 10, y + 10), fill=GRID_COLORS[int(value)])
        # Same top crop as the grayscale input, drawn over the gameplay map.
        draw.rectangle((1, 39, 175, 164), outline=CROP, width=2)
        grid = grid.resize((self.px(177), self.px(166)), Image.Resampling.NEAREST)
        photo = ImageTk.PhotoImage(grid, master=self.root)
        self.place("image", (self.px(40), self.px(120)), image=photo, anchor="nw")

    def network_columns(self, activations, action_count):
        spacing = (288 - 80) / len(activations)
        columns = [
            [(80 + column * spacing, 424 + node * 176 / max(1, len(values) - 1))
             for node in range(len(values))]
            for column, values in enumerate(activations)
        ]
        columns.append([(288, 424 + index * 176 / max(1, action_count - 1))
                        for index in range(action_count)])
        return columns

    def decision_path(self, activations, weights, action):
        """Links that carry the most signal into the chosen action, layer by layer."""
        links, nodes = set(), {(len(activations), action)}
        frontier = {action}
        for layer in range(len(weights) - 1, -1, -1):
            reached = set()
            keep = 3 if layer == len(weights) - 1 else 2
            for target in frontier:
                row = weights[layer][target]
                signal = sorted(((activations[layer][source] * weight, source)
                                 for source, weight in enumerate(row)), reverse=True)
                for strength, source in signal[:keep]:
                    if strength > 0:
                        links.add((layer, target, source))
                        reached.add(source)
            nodes |= {(layer, source) for source in reached}
            frontier = reached
        return links, nodes

    def draw_network(self, diagram, probabilities, action):
        if diagram is None:
            return
        layers, activations, _ = diagram
        columns = self.network_columns(activations, len(probabilities))
        headers = [(name, f"{len(nodes)} de {number(size)}")
                   for (name, size), nodes in zip(layers, columns)]
        headers.append(("Ações", str(len(probabilities))))
        for (name, count), nodes in zip(headers, columns):
            x = nodes[0][0]
            self.label(x, 380, name, 12, SECONDARY, tag="telemetry", anchor="n")
            self.label(x, 396, count, 11, MUTED, tag="telemetry", anchor="n", mono=True)
        for index, (_, y) in enumerate(columns[-1]):
            chosen = index == action
            self.label(304, y - 5, ACTIONS[index], 13, TEXT if chosen else SECONDARY, chosen,
                       tag="telemetry")
        self.draw_network_graph(diagram, probabilities, action)

    def draw_network_graph(self, diagram, probabilities, action):
        left, top = 64, 408
        now = time.monotonic()
        drawn_at, drawn_action = self.network_drawn
        if self.network_image is not None and action == drawn_action and now - drawn_at < .1:
            self.place("image", (self.px(left), self.px(top)), image=self.network_image, anchor="nw")
            return
        self.network_drawn = (now, action)
        _, activations, weights = diagram
        columns = self.network_columns(activations, len(probabilities))
        path_links, path_nodes = self.decision_path(activations, weights, action)
        width, height = 236, 204
        supersampling = 2
        graph = Image.new("RGB", (width * supersampling, height * supersampling), CARD)
        draw = ImageDraw.Draw(graph)
        radius = 7

        def point(x, y):
            return (round((x - left) * supersampling), round((y - top) * supersampling))

        def curve(source, target):
            (sx, sy), (tx, ty) = source, target
            sx += radius
            tx -= radius
            points = []
            for sample in range(25):
                progress = sample / 24
                ease = progress * progress * (3 - 2 * progress)
                points.append(point(sx + (tx - sx) * progress, sy + (ty - sy) * ease))
            return points

        # Quiet weights first: hairlines whose brightness and width follow |weight|.
        highlighted = []
        for layer, (sources, targets, matrix) in enumerate(zip(columns, columns[1:], weights)):
            for target_index, (target, row) in enumerate(zip(targets, matrix)):
                strongest = sorted(range(len(row)), key=lambda index: abs(row[index]),
                                   reverse=True)[:3]
                for source_index in range(len(row)):
                    strength = abs(row[source_index])
                    if (layer, target_index, source_index) in path_links:
                        highlighted.append((sources[source_index], target, strength))
                    elif source_index in strongest and strength > 0:
                        draw.line(curve(sources[source_index], target),
                                  fill=mix(CARD, TEXT, .08 + .18 * strength),
                                  width=round((.8 + strength) * supersampling), joint="curve")
        for source, target, strength in highlighted:
            draw.line(curve(source, target), fill=ACCENT,
                      width=round((1.4 + strength) * supersampling), joint="curve")

        def node(x, y, fill, outline, ring=1.):
            draw.ellipse((*point(x - radius, y - radius), *point(x + radius, y + radius)),
                         fill=fill, outline=outline, width=round(ring * supersampling))

        for column, (nodes, values) in enumerate(zip(columns, activations)):
            for index, ((x, y), level) in enumerate(zip(nodes, values)):
                on_path = (column, index) in path_nodes
                node(x, y, mix(RAISED, "#C8C8CD", math.sqrt(level)),
                     ACCENT if on_path else LINE, 1.6 if on_path else 1.)
        peak = max(probabilities) or 1.
        for index, ((x, y), probability) in enumerate(zip(columns[-1], probabilities)):
            if index == action:
                node(x, y, ACCENT, ACCENT)
            else:
                node(x, y, mix(RAISED, "#C8C8CD", .6 * probability / peak), LINE)

        graph = graph.resize((self.px(width), self.px(height)), Image.Resampling.BOX)
        self.network_image = ImageTk.PhotoImage(graph, master=self.root)
        self.place("image", (self.px(left), self.px(top)), image=self.network_image, anchor="nw")

    def draw_telemetry(self, snapshot):
        grid, action, probabilities, diagram, metrics = snapshot
        self.canvas.delete("startup")
        self.slot_index = 0
        self.draw_grid(grid)
        self.draw_network(diagram, probabilities, action)
        self.draw_actions(probabilities, action)

        reward = metrics["reward"]
        values = ((232, 192, number(metrics["episode"])),
                  (332, 192, number(metrics["total_steps"])),
                  (232, 232, f'{number(metrics["current"])} px'),
                  (332, 232, f'{number(metrics["best"])} px'),
                  (232, 272, f'{"+" if reward >= 0 else "−"}{number(abs(reward), 2)}'))
        for x, y, value in values:
            self.label(x, y, value, 15, bold=True, tag="telemetry", mono=True)
        last = metrics["last_result"]
        result = "Nenhum episódio concluído"
        if last:
            episode, reason, distance, _ = last
            result = f"Episódio {episode}: {reason.lower()} em {number(distance)} px"
        self.label(40, 296, result, 12, MUTED, tag="telemetry")
        self.finish_frame()

    def draw_actions(self, probabilities, action):
        if not probabilities:
            return
        # Two rows of three, in the same order as the network outputs.
        for index, probability in enumerate(probabilities):
            column, row = index % 3, index // 3
            left, top, width = 480 + column * 168, 600 + row * 26, 144
            chosen = index == action
            color = TEXT if chosen else SECONDARY
            self.label(left, top, ACTIONS[index], 12, color, chosen, "telemetry")
            self.label(left + width, top, f"{number(probability * 100, 1)}%", 12, color,
                       chosen, "telemetry", "ne", mono=True)
            self.rect(left, top + 16, width, 3, RAISED, "telemetry")
            self.rect(left, top + 16, max(1., width * probability), 3,
                      ACCENT if chosen else MUTED, "telemetry")

    def run(self, env, session):
        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(session)

            embedded = None

            def refresh():
                nonlocal embedded
                pending = self.pending_window
                process = self.pending_process
                waiting = process is not None and (embedded is None or embedded[0] != process[0])
                if waiting:
                    episode, pid = process
                    if pending is not None and pending[0] == episode:
                        if WINDOWS:
                            self.game = pending[1]
                            self.align_game()
                            embedded = pending
                        elif self.embed_game(pending[1], map_now=True):
                            embedded = pending
                    elif not WINDOWS:
                        window_id = self.find_game_window(pid)
                        if window_id is not None and self.embed_game(window_id, map_now=False):
                            embedded = (episode, window_id)
                if not WINDOWS:
                    self.handle_game_events()
                if self.stage != self.shown_stage:  # a sessão trocou de fase
                    self.shown_stage = self.stage
                    self.root.title(f"Mario RL Agent · Mundo {self.stage}")
                snapshot = self.latest
                if snapshot is not None and snapshot is not self.rendered:
                    self.draw_telemetry(snapshot)
                    self.rendered = snapshot
                if future.done():
                    self.root.quit()
                else:
                    self.root.after(15, refresh)

            self.root.protocol("WM_DELETE_WINDOW", env.request_stop)
            self.root.after(0, refresh)
            try:
                self.root.mainloop()
            finally:
                env.request_stop()
                self.root.destroy()
                if not WINDOWS:
                    self.x11.close()
            future.result()

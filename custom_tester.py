"""
custom_tester.py
─────────────────────────────────────────────────────────────────────
Interactive digit tester for your scratch-built neural network.

1.  Run your training script first so weights.json is generated.
2.  Run this file: python custom_tester.py
3.  Click / drag on the 10×10 grid to draw a digit.
4.  The network predicts in real time.
5.  Right-click any cell to erase it.
─────────────────────────────────────────────────────────────────────
"""

import json, os, math, tkinter as tk
from tkinter import messagebox

WEIGHTS_PATH = os.path.join(os.path.dirname(__file__), "weights.json")

def load_weights():
    if not os.path.exists(WEIGHTS_PATH):
        return None
    with open(WEIGHTS_PATH, "r") as f:
        return json.load(f)

w = load_weights()
if w is None:
    root = tk.Tk()
    root.withdraw()  # hide blank window
    messagebox.showerror(
        "Weights not found",
        "weights.json not found.\n\n"
        "Run NeuralNetwork.py first to train and save the model.\n\n"
        f"Expected location:\n{WEIGHTS_PATH}"
    )
    raise SystemExit

weights_ih   = w["weights_ih"]
weights_ho   = w["weights_ho"]
biases_h     = w["biases_h"]
biases_o     = w["biases_o"]
hidden_nodes = w["hidden_nodes"]
output_nodes = w["output_nodes"]
input_nodes  = w["input_nodes"]

# ── 2. Forward pass ───────────────────────────────────────────────────
def sigmoid(x: float) -> float:
    if x < -700: return 0.0
    if x >  700: return 1.0
    return 1.0 / (1.0 + math.exp(-x))

def forward(inputs: list[int]) -> list[float]:
    hidden = [
        sigmoid(biases_h[h] + sum(inputs[i] * weights_ih[h][i] for i in range(input_nodes)))
        for h in range(hidden_nodes)
    ]
    return [
        sigmoid(biases_o[o] + sum(hidden[h] * weights_ho[o][h] for h in range(hidden_nodes)))
        for o in range(output_nodes)
    ]

# ── 3. GUI ────────────────────────────────────────────────────────────
CELL   = 44          # px per grid cell
GRID   = 10          # 10×10
PAD    = 16          # outer padding
BAR_W  = 220         # max width of confidence bar
COLORS = {
    "on":    "#1a1a2e",
    "off":   "#f0f0f0",
    "grid":  "#cccccc",
    "bar":   "#4361ee",
    "best":  "#06d6a0",
    "bg":    "#ffffff",
    "panel": "#f8f8f8",
}

class DigitTester(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Neural Network — Custom Digit Tester")
        self.resizable(False, False)
        self.configure(bg=COLORS["bg"])

        self.pixels = [0] * (GRID * GRID)   # flat 100-element grid
        self._painting = 0                   # 1 = drawing, -1 = erasing

        self._build_ui()
        self._refresh_bars([0.0] * output_nodes)

    # ── Layout ──────────────────────────────────────────────────────
    def _build_ui(self):
        canvas_w = GRID * CELL
        canvas_h = GRID * CELL

        # ── Left: drawing canvas ──
        left = tk.Frame(self, bg=COLORS["bg"], padx=PAD, pady=PAD)
        left.grid(row=0, column=0, sticky="nsew")

        tk.Label(
            left, text="Draw a digit (0–9)", bg=COLORS["bg"],
            font=("Segoe UI", 11, "bold"), anchor="w"
        ).pack(anchor="w", pady=(0, 6))

        self.canvas = tk.Canvas(
            left, width=canvas_w, height=canvas_h,
            bg=COLORS["off"], highlightthickness=1, highlightbackground=COLORS["grid"],
            cursor="pencil"
        )
        self.canvas.pack()

        # Draw grid cells
        self.rects = []
        for r in range(GRID):
            for c in range(GRID):
                x0, y0 = c * CELL, r * CELL
                rect = self.canvas.create_rectangle(
                    x0, y0, x0 + CELL, y0 + CELL,
                    fill=COLORS["off"], outline=COLORS["grid"], width=1
                )
                self.rects.append(rect)

        # Mouse bindings
        self.canvas.bind("<ButtonPress-1>",   self._on_press_draw)
        self.canvas.bind("<ButtonPress-3>",   self._on_press_erase)
        self.canvas.bind("<B1-Motion>",       self._on_drag)
        self.canvas.bind("<B3-Motion>",       self._on_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_release)
        self.canvas.bind("<ButtonRelease-3>", self._on_release)

        # Buttons
        btn_row = tk.Frame(left, bg=COLORS["bg"])
        btn_row.pack(fill="x", pady=(10, 0))

        tk.Button(
            btn_row, text="🗑  Clear", command=self._clear,
            bg="#e63946", fg="white", relief="flat",
            font=("Segoe UI", 10), padx=12, pady=4, cursor="hand2"
        ).pack(side="left", padx=(0, 8))

        tk.Button(
            btn_row, text="📋  Show grid", command=self._show_grid,
            bg="#4361ee", fg="white", relief="flat",
            font=("Segoe UI", 10), padx=12, pady=4, cursor="hand2"
        ).pack(side="left")

        # ── Right: prediction panel ──
        right = tk.Frame(self, bg=COLORS["panel"], padx=PAD, pady=PAD)
        right.grid(row=0, column=1, sticky="nsew")

        tk.Label(
            right, text="Prediction", bg=COLORS["panel"],
            font=("Segoe UI", 11, "bold"), anchor="w"
        ).pack(anchor="w", pady=(0, 4))

        self.pred_label = tk.Label(
            right, text="—", bg=COLORS["panel"],
            font=("Segoe UI", 48, "bold"), fg=COLORS["bar"]
        )
        self.pred_label.pack()

        self.conf_label = tk.Label(
            right, text="draw something to start", bg=COLORS["panel"],
            font=("Segoe UI", 10), fg="#666666"
        )
        self.conf_label.pack(pady=(0, 12))

        # Confidence bars for each digit
        bars_frame = tk.Frame(right, bg=COLORS["panel"])
        bars_frame.pack(fill="x")

        self.bar_canvases = []
        self.bar_rects    = []
        self.bar_pct_lbls = []

        for d in range(output_nodes):
            row = tk.Frame(bars_frame, bg=COLORS["panel"])
            row.pack(fill="x", pady=1)

            tk.Label(
                row, text=str(d), width=2, bg=COLORS["panel"],
                font=("Segoe UI Mono", 10, "bold"), anchor="e"
            ).pack(side="left")

            bg_c = tk.Canvas(row, width=BAR_W, height=18, bg="#e9ecef",
                             highlightthickness=0)
            bg_c.pack(side="left", padx=(6, 6))
            bar = bg_c.create_rectangle(0, 0, 0, 18, fill=COLORS["bar"], width=0)

            pct = tk.Label(row, text="0.0%", width=6, anchor="w",
                           bg=COLORS["panel"], font=("Segoe UI", 9), fg="#444444")
            pct.pack(side="left")

            self.bar_canvases.append(bg_c)
            self.bar_rects.append(bar)
            self.bar_pct_lbls.append(pct)

        # Separator + tip
        tk.Frame(right, bg=COLORS["grid"], height=1).pack(fill="x", pady=(14, 8))
        tk.Label(
            right,
            text="Left-click / drag → draw\nRight-click / drag → erase",
            bg=COLORS["panel"], font=("Segoe UI", 9), fg="#888888",
            justify="left"
        ).pack(anchor="w")

    # ── Mouse event helpers ─────────────────────────────────────────
    def _cell_at(self, event) -> int | None:
        col = event.x // CELL
        row = event.y // CELL
        if 0 <= col < GRID and 0 <= row < GRID:
            return row * GRID + col
        return None

    def _on_press_draw(self, event):
        self._painting = 1
        self._set_cell(event, 1)

    def _on_press_erase(self, event):
        self._painting = -1
        self._set_cell(event, 0)

    def _on_drag(self, event):
        if self._painting == 1:
            self._set_cell(event, 1)
        elif self._painting == -1:
            self._set_cell(event, 0)

    def _on_release(self, event):
        self._painting = 0

    def _set_cell(self, event, value: int):
        idx = self._cell_at(event)
        if idx is None:
            return
        if self.pixels[idx] == value:
            return           # already correct — skip redraw + inference
        self.pixels[idx] = value
        self.canvas.itemconfig(
            self.rects[idx],
            fill=COLORS["on"] if value else COLORS["off"]
        )
        self._predict()

    # ── Prediction ──────────────────────────────────────────────────
    def _predict(self):
        if not any(self.pixels):          # blank canvas
            self.pred_label.config(text="—", fg=COLORS["bar"])
            self.conf_label.config(text="draw something to start")
            self._refresh_bars([0.0] * output_nodes)
            return

        outputs   = forward(self.pixels)
        predicted = outputs.index(max(outputs))
        confidence = max(outputs) * 100

        self.pred_label.config(text=str(predicted), fg=COLORS["best"])
        self.conf_label.config(
            text=f"Confidence: {confidence:.1f}%",
            fg="#333333"
        )
        self._refresh_bars(outputs, predicted)

    def _refresh_bars(self, outputs: list[float], best: int = -1):
        for d, (bg_c, rect, pct_lbl) in enumerate(
            zip(self.bar_canvases, self.bar_rects, self.bar_pct_lbls)
        ):
            width = int(outputs[d] * BAR_W)
            bg_c.coords(rect, 0, 0, width, 18)
            color = COLORS["best"] if d == best else COLORS["bar"]
            bg_c.itemconfig(rect, fill=color)
            pct_lbl.config(text=f"{outputs[d]*100:.1f}%")

    # ── Utilities ────────────────────────────────────────────────────
    def _clear(self):
        self.pixels = [0] * (GRID * GRID)
        for rect in self.rects:
            self.canvas.itemconfig(rect, fill=COLORS["off"])
        self.pred_label.config(text="—", fg=COLORS["bar"])
        self.conf_label.config(text="draw something to start")
        self._refresh_bars([0.0] * output_nodes)

    def _show_grid(self):
        """Ask for a label then append the drawn digit directly to dataset.py."""
        if not any(self.pixels):
            messagebox.showwarning("Empty grid", "Draw a digit first!")
            return

        # ── Ask which digit this is ──
        popup = tk.Toplevel(self)
        popup.title("Save to dataset")
        popup.resizable(False, False)
        popup.grab_set()                      # block main window until done

        tk.Label(popup, text="Which digit did you draw?",
                 font=("Segoe UI", 11), pady=10).pack()

        btn_frame = tk.Frame(popup)
        btn_frame.pack(pady=(0, 12))

        chosen = tk.IntVar(value=-1)

        def pick(d):
            chosen.set(d)
            popup.destroy()

        for d in range(10):
            tk.Button(
                btn_frame, text=str(d), width=4, font=("Segoe UI", 11, "bold"),
                bg="#4361ee", fg="white", relief="flat", cursor="hand2",
                command=lambda d=d: pick(d)
            ).grid(row=0, column=d, padx=2)

        tk.Button(popup, text="Cancel", command=popup.destroy,
                  font=("Segoe UI", 9), relief="flat").pack(pady=(0, 8))

        self.wait_window(popup)

        label = chosen.get()
        if label == -1:
            return                            # user cancelled

        # ── Build the dataset entry string ──
        rows = []
        for r in range(GRID):
            row_vals = [str(self.pixels[r * GRID + c]) for c in range(GRID)]
            rows.append("         " + ",".join(row_vals) + ",")

        pixel_block = "\n".join(rows)

        entry = (
            f"\n    # ── DIGIT {label} (custom variant) ──\n"
            f"    (\n"
            f"        [{pixel_block}\n"
            f"        ], {label},\n"
            f"    ),"
        )

        # ── Find dataset.py and inject before the closing ] ──
        dataset_path = os.path.join(os.path.dirname(__file__), "dataset.py")
        if not os.path.exists(dataset_path):
            messagebox.showerror("Not found", f"Could not find:\n{dataset_path}")
            return

        with open(dataset_path, "r", encoding="utf-8") as f:
            content = f.read()

        # Insert before the last closing bracket of the list
        insert_pos = content.rfind("]")
        if insert_pos == -1:
            messagebox.showerror("Parse error", "Couldn't find the closing ] in dataset.py")
            return

        new_content = content[:insert_pos] + entry + "\n" + content[insert_pos:]

        with open(dataset_path, "w", encoding="utf-8") as f:
            f.write(new_content)

        # ── Also print to console for reference ──
        print(f"\n✅  Digit {label} saved to dataset.py")
        print(entry)

        messagebox.showinfo(
            "Saved!",
            f"Digit '{label}' appended to dataset.py\n\n"
            "Re-run NeuralNetwork.py to retrain with the new sample."
        )

if __name__ == "__main__":
    app = DigitTester()
    app.mainloop()
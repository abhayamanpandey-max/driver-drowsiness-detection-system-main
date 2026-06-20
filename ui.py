# -*- coding: utf-8 -*-
"""
Created on Tue Dec 31 17:27:12 2019
@author: Lenovo
"""
import tkinter as tk
from tkinter import ttk
import subprocess
import sys
from threading import Thread

# ---------------- FUNCTION TO RUN SCRIPTS ----------------
def run_script(script_name):
    def target():
        subprocess.call([sys.executable, script_name])
    Thread(target=target, daemon=True).start()

def face():
    run_script("face-try.py")

def blink():
    run_script("blinkDetect.py")

def lane():
    run_script("lanedetection.py")

# ---------------- MAIN WINDOW ----------------
root = tk.Tk()
root.title("🚗 Drowsiness Detection System")
root.geometry("400x600")
root.resizable(False, False)

# Gradient background using Canvas
canvas = tk.Canvas(root, width=400, height=600)
canvas.pack(fill="both", expand=True)

for i in range(0, 600):
    color = f'#%02x%02x%02x' % (20, 20 + i//5, 40 + i//3)
    canvas.create_line(0, i, 400, i, fill=color)

# ---------------- TITLE ----------------
title = tk.Label(root, text="Drowsiness Detection", 
                 font=("Helvetica", 20, "bold"), 
                 bg="#1a1a2e", fg="white")
title.place(relx=0.5, y=60, anchor="center")

subtitle = tk.Label(root, text="Stay Safe While Driving 🚘", 
                    font=("Helvetica", 11), 
                    bg="#1a1a2e", fg="lightgray")
subtitle.place(relx=0.5, y=100, anchor="center")

# ---------------- BUTTON STYLE ----------------
style = ttk.Style()
style.theme_use('clam')

style.configure("Custom.TButton",
                font=("Helvetica", 13, "bold"),
                padding=10,
                foreground="white",
                background="#ff6b6b")

style.map("Custom.TButton",
          background=[("active", "#ff3b3b")])

# ---------------- BUTTONS ----------------
btn_face = ttk.Button(root, text="👤 Face Detection", style="Custom.TButton", command=face)
btn_face.place(relx=0.5, y=180, anchor="center", width=250)

btn_blink = ttk.Button(root, text="👁 Blink Detection", style="Custom.TButton", command=blink)
btn_blink.place(relx=0.5, y=250, anchor="center", width=250)

btn_lane = ttk.Button(root, text="🛣 Lane Detection", style="Custom.TButton", command=lane)
btn_lane.place(relx=0.5, y=320, anchor="center", width=250)

btn_quit = ttk.Button(root, text="❌ Exit", style="Custom.TButton", command=root.destroy)
btn_quit.place(relx=0.5, y=400, anchor="center", width=200)

# ---------------- FOOTER ----------------
footer = tk.Label(root, text="AI Powered Safety System", 
                  font=("Helvetica", 9), 
                  bg="#1a1a2e", fg="gray")
footer.place(relx=0.5, y=550, anchor="center")

# ---------------- RUN ----------------
root.mainloop()
import tkinter as tk
from tkinter import ttk, messagebox
import subprocess
import os
import threading
import sys

face_proc = None
blink_proc = None
is_dark_mode = False
is_fullscreen = False

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PYTHON_EXE = sys.executable

def run_face_detection(btn_face=None):
    global face_proc
    script = os.path.join(BASE_DIR, "face-try.py")
    if not os.path.exists(script):
        messagebox.showerror("Error", f"Script 'face-try.py' not found.")
        return
    if btn_face:
        btn_face.config(state=tk.DISABLED)
    try:
        face_proc = subprocess.Popen(
            [PYTHON_EXE, script],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE
        )
        def check_proc():
            try:
                stdout, stderr = face_proc.communicate()
                if face_proc.returncode != 0:
                    error_msg = stderr.decode() if stderr else "Unknown error"
                    messagebox.showerror("Face Detection Error",
                        f"face-try.py exited with code {face_proc.returncode}:\n{error_msg}")
            except Exception as e:
                messagebox.showerror("Error", f"Failed to run face detection:\n{e}")
            finally:
                if btn_face:
                    btn_face.config(state=tk.NORMAL)
        threading.Thread(target=check_proc, daemon=True).start()
    except Exception as e:
        messagebox.showerror("Error", f"Failed to start face detection:\n{e}")
        if btn_face:
            btn_face.config(state=tk.NORMAL)

def run_blink_detection(btn_blink=None):
    global blink_proc
    script = os.path.join(BASE_DIR, "blinkDetect.py")
    if not os.path.exists(script):
        messagebox.showerror("Error", f"Script 'blinkDetect.py' not found in:\n{BASE_DIR}")
        return
    if btn_blink:
        btn_blink.config(state=tk.DISABLED)
    def call_script():
        global blink_proc
        try:
            blink_proc = subprocess.Popen([PYTHON_EXE, script], cwd=BASE_DIR)
            blink_proc.wait()
        except Exception as e:
            messagebox.showerror("Error", f"Failed to run blink detection:\n{e}")
        finally:
            if btn_blink:
                btn_blink.config(state=tk.NORMAL)
    threading.Thread(target=call_script, daemon=True).start()

def toggle_fullscreen(root, btn_fullscreen=None):
    global is_fullscreen
    is_fullscreen = not is_fullscreen
    root.attributes("-fullscreen", is_fullscreen)
    if btn_fullscreen:
        btn_fullscreen.config(text="Exit Fullscreen" if is_fullscreen else "Fullscreen")

def exit_fullscreen(root, btn_fullscreen=None):
    global is_fullscreen
    if is_fullscreen:
        is_fullscreen = False
        root.attributes("-fullscreen", False)
        if btn_fullscreen:
            btn_fullscreen.config(text="Fullscreen")

def toggle_theme(root, frame, toggle_btn, title_label, subtitle_label, divider, status_label, bottom_frame):
    global is_dark_mode
    if is_dark_mode:
        bg, fg, div = "#f5f5f5", "#222222", "#cccccc"
        toggle_btn.config(text="Dark Mode")
    else:
        bg, fg, div = "#2b2b2b", "#eeeeee", "#555555"
        toggle_btn.config(text="Light Mode")

    root.configure(bg=bg)
    frame.configure(style="Main.TFrame")
    title_label.configure(bg=bg, fg=fg)
    subtitle_label.configure(bg=bg, fg="#888888")
    divider.configure(bg=div)
    status_label.configure(bg=bg, fg="#888888")
    bottom_frame.configure(bg=bg)
    ttk.Style().configure("Main.TFrame", background=bg)
    is_dark_mode = not is_dark_mode

def on_quit(root):
    exit_fullscreen(root)
    if face_proc and face_proc.poll() is None:
        face_proc.terminate()
        face_proc.wait()
    if blink_proc and blink_proc.poll() is None:
        blink_proc.terminate()
        blink_proc.wait()
    root.destroy()

def main():
    root = tk.Tk()
    root.title("Driver Drowsiness Detection System")
    root.geometry("480x380")
    root.configure(bg="#f5f5f5")
    root.resizable(False, False)

    style = ttk.Style()
    style.theme_use("clam")
    style.configure("Main.TFrame", background="#f5f5f5")

    style.configure("TButton",
        font=("Segoe UI", 11),
        padding=10,
        borderwidth=1,
        relief="solid",
        background="#ffffff",
        foreground="#222222"
    )
    style.map("TButton",
        background=[("active", "#e0e0e0"), ("disabled", "#f0f0f0")],
        foreground=[("disabled", "#aaaaaa")]
    )

    # Title
    title_label = tk.Label(root,
        text="Driver Drowsiness Detection",
        font=("Segoe UI", 15, "bold"),
        bg="#f5f5f5", fg="#222222"
    )
    title_label.pack(pady=(30, 4))

    subtitle_label = tk.Label(root,
        text="Stay alert. Stay safe.",
        font=("Segoe UI", 9),
        bg="#f5f5f5", fg="#888888"
    )
    subtitle_label.pack()

    divider = tk.Frame(root, bg="#cccccc", height=1, width=380)
    divider.pack(pady=(15, 20))

    # Buttons
    frame = ttk.Frame(root, padding=10, style="Main.TFrame")
    frame.pack()

    btn_face = ttk.Button(frame, text="Face Detection", width=18)
    btn_face.config(command=lambda: run_face_detection(btn_face))
    btn_face.grid(row=0, column=0, padx=12, pady=8)

    btn_blink = ttk.Button(frame, text="Blink Detection", width=18)
    btn_blink.config(command=lambda: run_blink_detection(btn_blink))
    btn_blink.grid(row=0, column=1, padx=12, pady=8)

    # Status
    status_label = tk.Label(root,
        text="System Ready",
        font=("Segoe UI", 9),
        bg="#f5f5f5", fg="#888888"
    )
    status_label.pack(pady=(12, 0))

    # Bottom
    bottom_frame = tk.Frame(root, bg="#f5f5f5")
    bottom_frame.pack(side=tk.BOTTOM, pady=20)

    btn_toggle = ttk.Button(bottom_frame, text="Dark Mode", width=12)
    btn_toggle.config(command=lambda: toggle_theme(
        root, frame, btn_toggle, title_label, subtitle_label, divider, status_label, bottom_frame))
    btn_toggle.grid(row=0, column=0, padx=8)

    btn_fullscreen = ttk.Button(bottom_frame, text="Fullscreen", width=12)
    btn_fullscreen.config(command=lambda: toggle_fullscreen(root, btn_fullscreen))
    btn_fullscreen.grid(row=0, column=1, padx=8)

    btn_quit = ttk.Button(bottom_frame, text="Close", width=10)
    btn_quit.config(command=lambda: on_quit(root))
    btn_quit.grid(row=0, column=2, padx=8)

    root.bind("<F11>", lambda event: toggle_fullscreen(root, btn_fullscreen))
    root.bind("<Escape>", lambda event: exit_fullscreen(root, btn_fullscreen))

    root.protocol("WM_DELETE_WINDOW", lambda: on_quit(root))
    root.mainloop()

if __name__ == "__main__":
    main()
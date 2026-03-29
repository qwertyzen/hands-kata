import customtkinter as ctk
import tkinter as tk
from PIL import Image, ImageTk
import cv2
import main2

class CenteredGestureGUI(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("Centered Gesture Dashboard")
        self.geometry("1280x720")
        ctk.set_appearance_mode("dark")

        # Configuration
        self.midpoint = 0.5
        self.last_y = {"pinch": None, "1 finger": None, "2 finger": None}
        self.canvas_size = 350
        self.ptr_radius = 15
        
        # INITIALIZE IN THE MIDDLE (175, 175)
        self.smooth_ptr = [float(self.canvas_size / 2), float(self.canvas_size / 2)]

        self.setup_ui()
        # The generator now operates in LIVE_STREAM mode internally
        self.tracker = main2.hand_tracker_generator()
        self.update_loop()

    def setup_ui(self):
        self.grid_columnconfigure(0, weight=3)
        self.grid_columnconfigure((1,2,3), weight=0)
        self.grid_columnconfigure(4, weight=1)

        self.video_label = ctk.CTkLabel(self, text="", corner_radius=15)
        self.video_label.grid(row=0, column=0, padx=20, pady=20, sticky="nsew")

        self.s1 = self.create_slider(1, "PINCH", "#1f538d")
        self.s2 = self.create_slider(2, "1-FINGER", "#2fa572")
        self.s3 = self.create_slider(3, "2-FINGER", "#a52f2f")

        self.canvas_frame = ctk.CTkFrame(self, corner_radius=15)
        self.canvas_frame.grid(row=0, column=4, padx=20, pady=20, sticky="nsew")
        ctk.CTkLabel(self.canvas_frame, text="XY POINTER (FIST)", font=("Arial", 14, "bold")).pack(pady=10)
        
        self.canvas = tk.Canvas(self.canvas_frame, width=self.canvas_size, height=self.canvas_size, 
                               bg="#1a1a1a", highlightthickness=2, highlightbackground="#333333")
        self.canvas.pack(padx=10, pady=10)
        
        # Set pointer to middle initially
        cx, cy = self.smooth_ptr
        self.ptr = self.canvas.create_oval(
            cx - self.ptr_radius, cy - self.ptr_radius,
            cx + self.ptr_radius, cy + self.ptr_radius,
            fill="#00ffcc", outline="white", width=2
        )

    def create_slider(self, col, txt, color):
        frame = ctk.CTkFrame(self, fg_color="transparent")
        frame.grid(row=0, column=col, padx=10, pady=20, sticky="ns")
        slider = ctk.CTkSlider(frame, from_=0, to=1, orientation="vertical", height=400, button_color=color)
        slider.set(self.midpoint)
        slider.pack(expand=True, pady=10)
        ctk.CTkLabel(frame, text=txt, font=("Arial", 12, "bold")).pack()
        return slider

    def update_loop(self):
        try:
            # next(self.tracker) now receives data from the asynchronous callback
            frame, gesture, x, y = next(self.tracker)
            self.apply_logic(gesture, x, y)
            
            img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            ctk_img = ImageTk.PhotoImage(img.resize((800, 600)))
            self.video_label.configure(image=ctk_img)
            self.video_label.image = ctk_img
        except StopIteration: return
        # A 10ms delay allows for high-frequency polling of the async stream
        self.after(10, self.update_loop)

    def apply_logic(self, gesture, x, y):
        # Velocity-based Sliders
        if gesture == "pinch":
            self.move_velocity(self.s1, "pinch", y)
        else:
            self.last_y["pinch"] = None
            curr = self.s1.get()
            if abs(curr - 0.5) > 0.01:
                self.s1.set(curr + (0.5 - curr) * 0.15)

        if gesture == "1 finger": self.move_velocity(self.s2, "1 finger", y)
        else: self.last_y["1 finger"] = None

        if gesture == "2 finger": self.move_velocity(self.s3, "2 finger", y)
        else: self.last_y["2 finger"] = None

        # Absolute Fist Mapping (Fluent Smooth)
        if gesture == "fist" and x is not None:
            target_x, target_y = x * self.canvas_size, y * self.canvas_size
            lerp = 0.25
            self.smooth_ptr[0] += (target_x - self.smooth_ptr[0]) * lerp
            self.smooth_ptr[1] += (target_y - self.smooth_ptr[1]) * lerp
            
            px = max(self.ptr_radius, min(self.canvas_size - self.ptr_radius, self.smooth_ptr[0]))
            py = max(self.ptr_radius, min(self.canvas_size - self.ptr_radius, self.smooth_ptr[1]))
            self.canvas.coords(self.ptr, px-self.ptr_radius, py-self.ptr_radius, px+self.ptr_radius, py+self.ptr_radius)

    def move_velocity(self, slider, key, cur_y):
        if self.last_y[key] is None:
            self.last_y[key] = cur_y
        else:
            dy = self.last_y[key] - cur_y
            # Keeps your existing proportional speed logic
            slider.set(max(0, min(1, slider.get() + (dy * 1.0))))
            self.last_y[key] = cur_y

if __name__ == "__main__":
    app = CenteredGestureGUI()
    app.mainloop()
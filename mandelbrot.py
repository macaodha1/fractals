import cupy as np
import matplotlib.pyplot as plt
import os
import subprocess
import time
import shutil

# FRAME SPECIFIC CONSTANTS
X_MIN, X_MAX, Y_MIN, Y_MAX, MAX_EPOCHS, PIXELS_H, PIXELS_V = -2.4, 1.2, -1.2, 1.2, 1000, 1500, 1000
# VIDEO SPECIFIC CONSTANTS
CENTER, NUM_FRAMES, ZOOM_PER_SECOND, FPS = (-0.063935408, -0.663226916), 100, 10, 20
# PATHS FOR SAVING FRAMES AND VIDEO
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FRAMES_DIR = os.path.join(BASE_DIR, "frames", "mandelbrot")
VIDEOS_DIR = os.path.join(BASE_DIR, "videos", "mandelbrot")

def clean_old_frames():
    os.makedirs(FRAMES_DIR, exist_ok=True)
    for filename in os.listdir(FRAMES_DIR):
        path = os.path.join(FRAMES_DIR, filename)
        if os.path.isfile(path) or os.path.islink(path):
            os.remove(path)
        elif os.path.isdir(path):
            shutil.rmtree(path)
    print("Cleaned old frames.")

def render_fractal(x_min, x_max, y_min, y_max, max_epochs, pixels_h, pixels_v):
    x = np.linspace(x_min, x_max, pixels_h)
    y = np.linspace(y_min, y_max, pixels_v)
    X, Y = np.meshgrid(x, y)

    C = X + 1j*Y
    Z = np.zeros_like(C)

    alive = np.ones_like(C, dtype='bool')
    died_after = np.full(C.shape, max_epochs, dtype=int)

    for i in range(max_epochs):
        Z[alive] = Z[alive]*Z[alive] + C[alive]
        died = alive & (np.abs(Z) >= 2)
        died_after[died] = i
        alive[died] = False

    return died_after

def zoom(center, num_frames, zoom_rate, fps):
    clean_old_frames()

    x_min_current, x_max_current = X_MIN, X_MAX
    y_min_current, y_max_current = Y_MIN, Y_MAX

    zoom_per_frame = zoom_rate**(1/fps)

    for i in range(num_frames):
        print(f"Rendering frame: {i+1}")
        frame_name = os.path.join(FRAMES_DIR, f"fractal{i}.png")
        x_min_current = center[0] - (center[0] - x_min_current)/zoom_per_frame
        x_max_current = center[0] + (x_max_current - center[0])/zoom_per_frame
        y_min_current = center[1] - (center[1] - y_min_current)/zoom_per_frame
        y_max_current = center[1] + (y_max_current - center[1])/zoom_per_frame

        frame = render_fractal(x_min_current, x_max_current, y_min_current, y_max_current, MAX_EPOCHS, PIXELS_H, PIXELS_V)
        progress = i/(num_frames)
        vmax = 255*(MAX_EPOCHS/255)**progress
        plt.imsave(frame_name, frame.get(), cmap='gray', vmin=0, vmax=vmax)
        

    ffmpeg = shutil.which("ffmpeg")

    if ffmpeg is None:
        raise RuntimeError("Error: FFmpeg was not found.")

    video_path = os.path.join(VIDEOS_DIR, "fractal_zoom.mp4")

    subprocess.run([
        ffmpeg,
        "-y",
        "-framerate", str(fps),
        "-i", os.path.join(FRAMES_DIR, "fractal%d.png"),
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        "-crf", "18",
        video_path
    ], check=True)

    print(f"\nVideo saved to: {video_path}")
    

tic = time.time()
zoom(CENTER, NUM_FRAMES, ZOOM_PER_SECOND, FPS)
toc = time.time()

print(f"Completed after {toc - tic}s")


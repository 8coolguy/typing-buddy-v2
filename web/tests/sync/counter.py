"""Frame-counter test video: 12-bit frame number as black/white squares, plus decode helper."""
import sys, numpy as np, cv2
W, H, BITS, SQ, Y0 = 480, 272, 12, 40, 100

def make(path, n, fps):
    with open(path, "wb") as f:
        f.write(f"YUV4MPEG2 W{W} H{H} F{fps}:1 Ip A1:1 C420jpeg\n".encode())
        for i in range(n):
            img = np.full((H, W, 3), 128, np.uint8)
            for b in range(BITS):
                v = 255 if (i >> b) & 1 else 0
                img[Y0:Y0 + SQ, b * SQ:(b + 1) * SQ] = v
            f.write(b"FRAME\n" + cv2.cvtColor(img, cv2.COLOR_BGR2YUV_I420).tobytes())

def read(img):  # BGR image at any scale -> counter
    h, w = img.shape[:2]
    sx, sy = w / W, h / H
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    v = 0
    for b in range(BITS):
        cx, cy = int((b * SQ + SQ / 2) * sx), int((Y0 + SQ / 2) * sy)
        if g[cy - 5:cy + 5, cx - 5:cx + 5].mean() > 128: v |= 1 << b
    return v

if __name__ == "__main__":
    make(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))

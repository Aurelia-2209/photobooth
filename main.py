import cv2
import numpy as np
import os

# -------------------- SETUP --------------------
os.makedirs("photos", exist_ok=True)

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

photo_count = 1
filter_mode = 0  # 0=Normal, 1=Gray, 2=Sepia, 3=Blur

# Smile stability variables
smile_frames = 0
cat_timer = 0
is_happy = False

# -------------------- LOAD CASCADES (SAFE) --------------------
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)
smile_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_smile.xml"
)

if face_cascade.empty() or smile_cascade.empty():
    print("❌ Haarcascade not loaded")
    exit()
else:
    print("✅ Haarcascade loaded safely from OpenCV")

# -------------------- LOAD CAT IMAGE --------------------
cat_img = cv2.imread("cat.png", cv2.IMREAD_UNCHANGED)

if cat_img is None:
    print("❌ cat.png not found (keep it in same folder)")
    exit()
else:
    print("✅ cat.png loaded")

print("Controls:")
print("c - Capture Photo")
print("f - Change Filter")
print("q - Quit")

# -------------------- FUNCTIONS --------------------
def apply_filter(frame, mode):
    if mode == 1:
        return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    elif mode == 2:
        kernel = np.array([[0.272, 0.534, 0.131],
                           [0.349, 0.686, 0.168],
                           [0.393, 0.769, 0.189]])
        return cv2.transform(frame, kernel)
    elif mode == 3:
        return cv2.GaussianBlur(frame, (15, 15), 0)
    return frame

def add_border(image, thickness=20, color=(0, 255, 255)):
    return cv2.copyMakeBorder(
        image,
        thickness, thickness, thickness, thickness,
        cv2.BORDER_CONSTANT,
        value=color
    )

def overlay_png(background, overlay, x, y):
    h, w = overlay.shape[:2]

    if overlay.shape[2] == 4:
        alpha = overlay[:, :, 3] / 255.0
        for c in range(3):
            background[y:y+h, x:x+w, c] = (
                alpha * overlay[:, :, c] +
                (1 - alpha) * background[y:y+h, x:x+w, c]
            )
    else:
        background[y:y+h, x:x+w] = overlay

# -------------------- MAIN LOOP --------------------
while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(
        gray, scaleFactor=1.3, minNeighbors=5
    )

    smile_detected = False

    for (x, y, w, h) in faces:
        roi_gray = gray[y:y+h, x:x+w]

        smiles = smile_cascade.detectMultiScale(
            roi_gray, scaleFactor=1.7, minNeighbors=20
        )

        if len(smiles) > 0:
            smile_detected = True

    # -------- SMILE STABILITY LOGIC (IMPORTANT) --------
    if smile_detected:
        smile_frames += 1
    else:
        smile_frames = 0

    # Smile must be stable for some frames
    if smile_frames >= 30:
        is_happy = True
        cat_timer = 10   # cat stays even if smile drops

    if cat_timer > 0:
        cat_timer -= 1
        is_happy = True
    else:
        is_happy = False

    # -------------------- FILTERS --------------------
    filtered = apply_filter(frame, filter_mode)
    if filter_mode == 1:
        filtered = cv2.cvtColor(filtered, cv2.COLOR_GRAY2BGR)

    final_frame = add_border(filtered)

    # -------------------- TEXT --------------------
    cv2.putText(final_frame, f"Filter: {filter_mode}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

    if is_happy:
        cv2.putText(final_frame, "Cat is happy 😸", (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    else:
        cv2.putText(final_frame, "Smile to make cat happy 🙂", (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    # -------------------- SHOW CAT ONLY WHEN HAPPY --------------------
    if is_happy:
        cat_resized = cv2.resize(cat_img, (150, 150))
        overlay_png(final_frame, cat_resized, 20, 100)

    cv2.imshow("Photo Booth", final_frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord('c'):
        filename = f"photos/photo_{photo_count}.jpg"
        cv2.imwrite(filename, final_frame)
        print(f"Saved {filename}")
        photo_count += 1

    elif key == ord('f'):
        filter_mode = (filter_mode + 1) % 4

    elif key == ord('q'):
        break

# -------------------- CLEANUP --------------------
cap.release()
cv2.destroyAllWindows()

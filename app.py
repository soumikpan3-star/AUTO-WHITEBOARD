from flask import Flask, render_template, Response, request
import cv2
import mediapipe as mp
import numpy as np

app = Flask(__name__)

# Mediapipe setups
mpHands = mp.solutions.hands
hands = mpHands.Hands(max_num_hands=1)

# Canvas and drawing settings
canvas = None
draw_color = (0, 0, 255)
brush_style = "marker"
camera_on = True

# Video capture
cap = cv2.VideoCapture(0)

# Track previous finger position for smooth lines
prev_x, prev_y = None, None


def count_raised_fingers(lm):
    fingers = 0
    # Index
    if lm[8].y < lm[6].y: fingers += 1
    # Middle
    if lm[12].y < lm[10].y: fingers += 1
    # Ring
    if lm[16].y < lm[14].y: fingers += 1
    # Pinky
    if lm[20].y < lm[18].y: fingers += 1
    # Thumb (sideways check)
    if lm[4].x < lm[3].x: fingers += 1
    return fingers


def gen_frames():
    global canvas, draw_color, prev_x, prev_y, camera_on

    while True:
        if not camera_on:
            # Blank screen if camera off
            blank = np.zeros((480, 640, 3), dtype=np.uint8)
            ret, buffer = cv2.imencode('.jpg', blank)
            yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
            continue

        success, img = cap.read()
        if not success:
            break

        img = cv2.flip(img, 1)
        h, w, _ = img.shape

        if canvas is None:
            canvas = np.zeros_like(img)

        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)

        if results.multi_hand_landmarks:
            lm = results.multi_hand_landmarks[0].landmark

            x_idx = int(lm[8].x * w)
            y_idx = int(lm[8].y * h)

            raised = count_raised_fingers(lm)

            # 5 fingers up → Erase
            if raised == 5:
                cv2.circle(canvas, (x_idx, y_idx), 60, (0, 0, 0), -1)
                prev_x, prev_y = None, None

            # Drawing mode → only index up
            elif raised == 1:
                if prev_x is not None:
                    thickness = 8

                    if brush_style == "marker":
                        thickness = 8
                        cv2.line(canvas, (prev_x, prev_y), (x_idx, y_idx), draw_color, thickness)

                    elif brush_style == "highlighter":
                        thickness = 25
                        overlay = canvas.copy()
                        cv2.line(overlay, (prev_x, prev_y), (x_idx, y_idx), draw_color, thickness)
                        canvas = cv2.addWeighted(overlay, 0.4, canvas, 0.6, 0)

                    elif brush_style == "neon":
                        thickness = 10
                        cv2.line(canvas, (prev_x, prev_y), (x_idx, y_idx), (255, 255, 255), thickness + 8)
                        cv2.line(canvas, (prev_x, prev_y), (x_idx, y_idx), draw_color, thickness)

                prev_x, prev_y = x_idx, y_idx

            else:
                prev_x, prev_y = None, None
        else:
            prev_x, prev_y = None, None

        # Merge
        img_gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
        _, inv = cv2.threshold(img_gray, 15, 255, cv2.THRESH_BINARY_INV)
        inv = cv2.cvtColor(inv, cv2.COLOR_GRAY2BGR)
        img = cv2.bitwise_and(img, inv)
        img = cv2.bitwise_or(img, canvas)

        ret, buffer = cv2.imencode('.jpg', img)
        yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')


@app.route('/')
def index():
    return render_template('index.html')

@app.route('/about')
def about():
    return render_template('about.html', title="About Us")

@app.route("/contact", methods=["GET","POST"])
def contact():
    if request.method == "POST":
        # Save or send the message here
        return render_template("contact.html", success=True)
    return render_template("contact.html", success=False)



@app.route('/video')
def video():
    return Response(gen_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/canvas_feed')
def canvas_feed():
    def generate():
        global canvas
        while True:
            if canvas is None:
                continue
            # encode canvas to jpeg
            ret, buffer = cv2.imencode('.jpg', canvas)
            frame = buffer.tobytes()
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
    return Response(generate(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')







@app.route('/set_color', methods=['POST'])
def set_color():
    global draw_color
    c = request.form.get("color")
    draw_color = tuple(map(int, c.split(',')))
    return "OK"


@app.route('/clear')
def clear():
    global canvas
    canvas = None
    return "OK"


@app.route('/style', methods=['POST'])
def set_style():
    global brush_style
    brush_style = request.form.get("style")
    return "OK"


@app.route('/toggle_cam')
def toggle_cam():
    global camera_on
    camera_on = not camera_on
    return "OK"


if __name__ == "__main__":
    app.run(debug=True)

from flask import Flask, render_template, Response, request, jsonify
import cv2
from ultralytics import YOLO
from email_alerts import EmailAlertSystem
import threading
import time
from playsound import playsound

app = Flask(__name__)

# ---------------- GLOBAL SETTINGS ----------------

crowd_limit = 6
alert_email = ""
system_running = False
last_alarm_time = 0

# Load models
crowd_model = YOLO("yolov8n.pt")
fire_model = YOLO("fire_model.pt")

cap = cv2.VideoCapture(0)

# Email system (sender fixed, receiver dynamic)
alert_system = None


# ---------------- CAMERA STREAM ----------------

def generate_frames():
    global system_running, crowd_limit, alert_email, alert_system, last_alarm_time

    while True:
        success, frame = cap.read()
        if not success:
            break

        # If monitoring stopped → just show camera
        if not system_running:
            _, buffer = cv2.imencode('.jpg', frame)
            frame_bytes = buffer.tobytes()

            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' +
                   frame_bytes + b'\r\n')
            continue

        alert_text = "SAFE"
        color = (0, 255, 0)

        # -------- Crowd Detection --------
        results = crowd_model(frame)

        person_count = 0
        for r in results:
            for box in r.boxes:
                if int(box.cls[0]) == 0:
                    person_count += 1

        # -------- Fire Detection --------
        fire_results = fire_model(frame)

        fire_label = ""
        fire_prob = 0

        for r in fire_results:
            if r.probs is not None:
                fire_label = r.names[r.probs.top1]
                fire_prob = r.probs.top1conf.item()

        # -------- ALERT LOGIC --------

        # FIRE ALERT
        if fire_label in ["fire_only", "smoke_and_fire_together"] and fire_prob > 0.6:
            alert_text = "FIRE DETECTED"
            color = (0, 0, 255)

            if alert_system:
                alert_system.send_alert("FIRE DETECTED", {})

        # CROWD ALERT
        elif person_count > crowd_limit:
            alert_text = "CROWD OVERLOAD"
            color = (0, 165, 255)

            if alert_system:
                alert_system.send_alert("OVERCROWD DETECTED", {})

        # -------- PLAY ALARM SOUND --------
        if alert_text != "SAFE":
            if time.time() - last_alarm_time > 5:  # 5-second cooldown
                last_alarm_time = time.time()
                threading.Thread(target=playsound, args=("alarm.mp3",), daemon=True).start()

        # -------- DRAW TEXT --------

        cv2.putText(frame, f"People: {person_count} / {crowd_limit}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)

        cv2.putText(frame, alert_text, (10, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, color, 3)

        # Convert to JPEG
        _, buffer = cv2.imencode('.jpg', frame)
        frame_bytes = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' +
               frame_bytes + b'\r\n')


# ---------------- ROUTES ----------------

@app.route('/')
def index():
    return render_template('index.html')


@app.route('/video')
def video():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


# -------- START MONITORING --------

@app.route('/start', methods=['POST'])
def start_monitoring():
    global crowd_limit, alert_email, system_running, alert_system

    data = request.json

    crowd_limit = int(data["crowd_limit"])
    alert_email = data["email"]

    # Initialize email system
    alert_system = EmailAlertSystem(
        sender_email="andriyakurian5@gmail.com",
        sender_password="dpdh lxgq srkf scoi",
        receiver_email=alert_email
    )

    system_running = True

    return jsonify({"status": "Monitoring Started"})


# -------- STOP MONITORING --------

@app.route('/stop', methods=['POST'])
def stop_monitoring():
    global system_running
    system_running = False

    return jsonify({"status": "Monitoring Stopped"})


# ---------------- RUN ----------------

if __name__ == "__main__":
    app.run(debug=True)

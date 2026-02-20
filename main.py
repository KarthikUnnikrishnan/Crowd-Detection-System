from flask import Flask, render_template, Response, request, jsonify
import cv2
from ultralytics import YOLO
import time
from email_alerts import EmailAlertSystem

app = Flask(__name__)

# ---------------- GLOBAL SETTINGS ----------------

crowd_limit = 3
alert_email = ""
system_running = False
alert_system = None

# ---------------- LOAD MODELS ----------------

crowd_model = YOLO("yolov8n.pt")
fire_model = YOLO("fire_model.pt")

# External camera index (0 = laptop cam)
cap = cv2.VideoCapture(0)

# ---------------- FRAME GENERATOR ----------------

def generate_frames():
    global system_running, alert_system, crowd_limit

    while True:
        success, frame = cap.read()
        if not success:
            break

        if system_running:

            alert_text = "SAFE"
            color = (0, 255, 0)

            # -------- Crowd Detection --------
            results = crowd_model(frame)

            person_count = 0
            for r in results:
                for box in r.boxes:
                    cls = int(box.cls[0])
                    if cls == 0:  # person class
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

            # 🔥 FIRE ALERT
            if fire_label in ["fire_only", "smoke_and_fire_together"] and fire_prob > 0.6:
                alert_text = "FIRE DETECTED"
                color = (0, 0, 255)

                if alert_system:
                    alert_system.send_alert(
                        "Fire Detected",
                        {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S")}
                    )

            # 👥 CROWD ALERT
            elif person_count > crowd_limit:
                alert_text = "CROWD OVERLOAD"
                color = (0, 165, 255)

                if alert_system:
                    alert_system.send_alert(
                        "Overcrowd Detected",
                        {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S")}
                    )

            # -------- DRAW TEXT --------

            cv2.putText(frame, f"People: {person_count} / {crowd_limit}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

            cv2.putText(frame, alert_text, (10, 70),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, color, 3)

        # -------- STREAM FRAME --------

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


# ---------------- START MONITORING ----------------

@app.route('/start', methods=['POST'])
def start_monitoring():
    global crowd_limit, alert_email, system_running, alert_system

    data = request.json

    crowd_limit = int(data.get("crowd_limit", 3))
    alert_email = data.get("email", "")

    system_running = True

    # Initialize Email Alert System with UI email
    alert_system = EmailAlertSystem(
        sender_email="andriyakurian5@gmail.com",
        sender_password="hlxpbncobskvwetw",  # App password (NO SPACES)
        receiver_email=alert_email
    )

    print("✅ Monitoring started")
    print("Crowd Limit:", crowd_limit)
    print("Alert Email:", alert_email)

    return jsonify({"status": "started"})


# ---------------- STOP MONITORING ----------------

@app.route('/stop', methods=['POST'])
def stop_monitoring():
    global system_running
    system_running = False

    print("🛑 Monitoring stopped")

    return jsonify({"status": "stopped"})


# ---------------- RUN SERVER ----------------

if __name__ == "__main__":
    app.run(debug=True)

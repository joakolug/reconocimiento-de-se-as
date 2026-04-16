import cv2
import mediapipe as mp
import time

# Detectar cámaras disponibles
print("Buscando cámaras...")
for i in range(5):
    cap_test = cv2.VideoCapture(i, cv2.CAP_DSHOW)
    if cap_test.isOpened():
        print(f"Cámara {i}: Disponible")
        cap_test.release()
    else:
        print(f"Cámara {i}: No disponible")

# Elegir la cámara (normalmente 0 es laptop, 1 es DroidCam)
CAMARA_INDEX = 1  # Cambia según la detección

print(f"\nUsando cámara {CAMARA_INDEX}")
cap = cv2.VideoCapture(CAMARA_INDEX, cv2.CAP_DSHOW)

# Resto del código igual...
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

ultimo_tiempo = time.time()
intervalo = 2

while True:
    ret, frame = cap.read()
    if not ret:
        print("No se pudo leer de la cámara")
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    result = hands.process(rgb)

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            mp_drawing.draw_landmarks(
                frame, 
                hand_landmarks, 
                mp_hands.HAND_CONNECTIONS
            )
            
            tiempo_actual = time.time()
            if tiempo_actual - ultimo_tiempo >= intervalo:
                print(f"\n--- Coordenadas ---")
                for id, lm in enumerate(hand_landmarks.landmark):
                    h, w, c = frame.shape
                    cx, cy = int(lm.x * w), int(lm.y * h)
                    print(f"Punto {id}: ({cx}, {cy})")
                print("-" * 30)
                ultimo_tiempo = tiempo_actual

    # Mostrar tiempo
    tiempo_restante = max(0, intervalo - (time.time() - ultimo_tiempo))
    cv2.putText(frame, f"Prox captura: {tiempo_restante:.1f}s", 
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 255), 2)
    
    cv2.imshow("Deteccion de Mano - DroidCam", frame)
    
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
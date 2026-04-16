import cv2
import mediapipe as mp
import time

# Configuración DroidCam - REEMPLAZA CON LA IP DE TU CELULAR
IP_CELULAR = "192.168.100.27"  # ← CAMBIA ESTO por la IP que aparece en DroidCam
PUERTO = "4747"

# URL de DroidCam
droidcam_url = f"http://{IP_CELULAR}:{PUERTO}/video"

print(f"Conectando a DroidCam en: {droidcam_url}")
print("Asegúrate que:")
print("1. El celular tiene DroidCam abierto")
print("2. Ambos dispositivos están en la misma red WiFi")
print("3. La IP es correcta\n")

cap = cv2.VideoCapture(droidcam_url)

if not cap.isOpened():
    print("ERROR: No se pudo conectar a DroidCam")
    print("Verifica la IP y que DroidCam esté ejecutándose")
    exit()

print("✓ Conectado a DroidCam exitosamente")

# Resto del código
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
        print("Error: No se reciben frames de DroidCam")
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
                print(f"\n--- Coordenadas (cada 2 segundos) ---")
                for id, lm in enumerate(hand_landmarks.landmark):
                    h, w, c = frame.shape
                    cx, cy = int(lm.x * w), int(lm.y * h)
                    print(f"Punto {id:2d}: ({cx:3d}, {cy:3d})")
                print("-" * 40)
                ultimo_tiempo = tiempo_actual

    # Mostrar información
    cv2.putText(frame, f"Prox captura: {max(0, intervalo - (time.time() - ultimo_tiempo)):.1f}s", 
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 255), 2)
    cv2.putText(frame, "DroidCam - WiFi", (10, 60), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    cv2.imshow("Deteccion de Mano - DroidCam", frame)
    
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
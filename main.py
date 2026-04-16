import cv2
import mediapipe as mp
import time

# Inicializar MediaPipe
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

# Crear instancia de Hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# Iniciar cámara
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

# Variables para controlar el tiempo
ultimo_tiempo = time.time()
intervalo = 2  # 2 segundos

while True:
    ret, frame = cap.read()
    if not ret:
        print("No se pudo abrir la cámara")
        break

    frame = cv2.flip(frame, 1)

    # Convertir a RGB
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Procesar imagen
    result = hands.process(rgb)

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            mp_drawing.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

            # Verificar si han pasado 2 segundos
            tiempo_actual = time.time()
            if tiempo_actual - ultimo_tiempo >= intervalo:
                print(f"\n--- Coordenadas de la mano (cada 2 segundos) ---")
                
                # Extraer y mostrar coordenadas de todos los puntos
                for id, lm in enumerate(hand_landmarks.landmark):
                    h, w, c = frame.shape
                    cx, cy = int(lm.x * w), int(lm.y * h)
                    
                    # Mostrar coordenadas
                    print(f"Punto {id:2d}: x={lm.x:.3f} | y={lm.y:.3f} | z={lm.z:.3f} | (px: {cx:3d}, py: {cy:3d})")
                    
                    # Dibujar círculo en los puntos
                    cv2.circle(frame, (cx, cy), 5, (255, 255, 255), -1)
                
                print(f"Total de puntos: {len(hand_landmarks.landmark)}")
                print("-" * 50)
                
                ultimo_tiempo = tiempo_actual

    # Mostrar tiempo hasta próxima captura
    tiempo_restante = max(0, intervalo - (time.time() - ultimo_tiempo))
    
    # Texto del contador
    cv2.putText(frame, f"Proxima captura: {tiempo_restante:.1f}s", 
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 255), 2)
    
    cv2.imshow("Deteccion de Mano", frame)

    # Presiona 'ESC' para salir
    if cv2.waitKey(1) & 0xFF == 27:
        print("\n--- Programa finalizado ---")
        break

# Liberar recursos
cap.release()
cv2.destroyAllWindows()
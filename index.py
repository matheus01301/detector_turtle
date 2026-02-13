import time
import threading
import random
import pyautogui
from pynput import keyboard

pyautogui.FAILSAFE = True
pyautogui.PAUSE = 0.05

INTERVALO_MIN = 6.5
INTERVALO_MAX = 7.0

running_event = threading.Event()   # começa DESLIGADO
exit_event = threading.Event()      # sair (N)
mouse_is_down = False
lock = threading.Lock()

def on_press(key):
    global mouse_is_down
    try:
        if not hasattr(key, "char") or key.char is None:
            return

        ch = key.char.lower()

        if ch == "r":
            # toggle liga/desliga
            if running_event.is_set():
                running_event.clear()
                with lock:
                    if mouse_is_down:
                        pyautogui.mouseUp(button="left")
                        mouse_is_down = False
                print("DESLIGADO (mouse solto). Aperte 'y' para LIGAR.")
            else:
                running_event.set()
                print("LIGADO (segurando mouse). Aperte 'y' para DESLIGAR.")

        elif ch == "n":
            # sair
            exit_event.set()
            running_event.clear()
            with lock:
                if mouse_is_down:
                    pyautogui.mouseUp(button="left")
                    mouse_is_down = False
            print("Encerrando (N).")
            return False

    except Exception:
        pass

def worker():
    global mouse_is_down
    while not exit_event.is_set():
        if not running_event.is_set():
            time.sleep(0.05)
            continue

        # liga: segura mouse
        with lock:
            if not mouse_is_down:
                pyautogui.mouseDown(button="left")
                mouse_is_down = True

        # enquanto ligado: aperta X em intervalos aleatórios entre 2 e 3s
        while running_event.is_set() and not exit_event.is_set():
            pyautogui.press("x")
            intervalo = random.uniform(INTERVALO_MIN, INTERVALO_MAX)
            if exit_event.wait(intervalo):
                break

        # desligou: solta mouse
        with lock:
            if mouse_is_down:
                pyautogui.mouseUp(button="left")
                mouse_is_down = False

def main():
    print("Estado inicial: DESLIGADO.")
    print("Aperte 'y' para LIGAR/DESLIGAR.")
    print("Aperte 'n' para SAIR.")
    print("Fail-safe: mova o mouse pro canto superior esquerdo para abortar.")
    print(f"Intervalo do 'x': aleatório entre {INTERVALO_MIN:.1f}s e {INTERVALO_MAX:.1f}s.")

    t = threading.Thread(target=worker, daemon=True)
    t.start()

    with keyboard.Listener(on_press=on_press) as listener:
        listener.join()

    exit_event.set()
    running_event.clear()
    with lock:
        if mouse_is_down:
            pyautogui.mouseUp(button="left")
    print("Finalizado.")

if __name__ == "__main__":
    main()

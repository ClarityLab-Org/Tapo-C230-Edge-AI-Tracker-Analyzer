from onvif import ONVIFCamera
import time

# --- CONFIGURATION ---
HOST = "192.168.138.233" #give your ip address
PORT = 2020          # Tapo uses port 2020 for ONVIF
USER = "tapoc230" #your camera account and password
PASSWORD = "tapoc230"

# --- CONNECT TO CAMERA ---
def connect_ptz():
    try:
        print(f"Connecting to ONVIF at {HOST}:{PORT}...")
        # Path to wsdl files is handled automatically by onvif-zeep usually
        my_cam = ONVIFCamera(HOST, PORT, USER, PASSWORD)
        
        # Create Media Service to get the Profile Token (Target ID)
        media = my_cam.create_media_service()
        profiles = media.GetProfiles()
        token = profiles[0].token
        
        # Create PTZ Service
        ptz = my_cam.create_ptz_service()
        
        # Get movement capabilities (ContinuousMove)
        request = ptz.create_type('ContinuousMove')
        request.ProfileToken = token
        
        print("PTZ System Connected!")
        return ptz, request, token
    
    except Exception as e:
        print(f"Connection Failed: {e}")
        return None, None, None

# --- MOVEMENT FUNCTIONS ---
def move_camera(ptz, request, pan_speed, tilt_speed):
    """
    Moves the camera.
    pan_speed: -1.0 (Left) to 1.0 (Right)
    tilt_speed: -1.0 (Down) to 1.0 (Up)
    """
    if ptz is None:
        return

    request = ptz.create_type('ContinuousMove')
    request.ProfileToken = token

    request.Velocity = {
        'PanTilt': {
            'x': pan_speed,
            'y': tilt_speed
        }
    }

    try:
        ptz.ContinuousMove(request)
    except Exception as e:
        print(f"Move Error: {e}")

def stop_camera(ptz, token):
    """Stops all movement immediately"""
    if ptz is None: return
    try:
        ptz.Stop({'ProfileToken': token})
    except Exception as e:
        print(f"Stop Error: {e}")

# --- DEMO: KEYBOARD CONTROL ---
# This part runs only if you run this file directly
if __name__ == "__main__":
    ptz, request, token = connect_ptz()
    
    if ptz:
        print("\n MANUAL CONTROL MODE")
        print("commands: 'w'=Up, 's'=Down, 'a'=Left, 'd'=Right, 'q'=Quit")
        
        try:
            while True:
                cmd = input("Enter command (wasd): ").strip().lower()
                
                if cmd == 'q':
                    break
                elif cmd == 'w':
                    print("Moving Up")
                    move_camera(ptz, request, 0, 1.0)
                    time.sleep(0.5) # Move for 0.5 seconds
                    stop_camera(ptz, token)
                elif cmd == 's':
                    print("Moving Down")
                    move_camera(ptz, request, 0, -1.0)
                    time.sleep(0.5)
                    stop_camera(ptz, token)
                elif cmd == 'a':
                    print("Moving Left")
                    move_camera(ptz, request, -1.0, 0)
                    time.sleep(0.5)
                    stop_camera(ptz, token)
                elif cmd == 'd':
                    print("Moving Right")
                    move_camera(ptz, request, 1.0, 0)
                    time.sleep(0.5)
                    stop_camera(ptz, token)
                else:
                    print("Unknown command")
                    
        except KeyboardInterrupt:
            pass
        finally:
            stop_camera(ptz, token)
            print("Connection Closed")

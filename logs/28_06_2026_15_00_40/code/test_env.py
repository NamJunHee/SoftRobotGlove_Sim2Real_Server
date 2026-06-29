import sys
print(sys.executable)
try:
    import cv2
    print("cv2 imported from", cv2.__file__)
except ImportError:
    print("cv2 not found")

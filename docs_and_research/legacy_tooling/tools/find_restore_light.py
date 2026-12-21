import sys
sys.stdout.reconfigure(encoding='utf-8')

with open(r'd:\Desktop\ar uco\aruco_face_3d_cpu\app_3d.py', 'r', encoding='utf-8') as f:
    lines = f.readlines()

for i, l in enumerate(lines):
    if 'lightingSettings' in l or 'Restore Lighting' in l:
        print(f'{i+1}: {l.strip()[:100]}')

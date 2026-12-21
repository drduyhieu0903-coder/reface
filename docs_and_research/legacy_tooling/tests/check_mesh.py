with open(r"D:\Desktop\ar uco\aruco_face_3d_depth\pipeline\module4_sfm.py", "r", encoding="utf-8") as f:
    text = f.read()

import re
matches = [m.start() for m in re.finditer(r'"mesh":', text)]
for idx in matches:
    line_no = text[:idx].count('\n') + 1
    print('Line', line_no, text[idx:idx+45].strip())

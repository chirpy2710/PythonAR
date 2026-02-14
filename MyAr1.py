import cv2
import numpy as np
import trimesh
import pyrender

# ---------- LOAD TARGET IMAGE ----------
target = cv2.imread("my.jpeg", 0)
h, w = target.shape

orb = cv2.ORB_create(3000)
kp1, des1 = orb.detectAndCompute(target, None)

bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

# ---------- LOAD GLB MODEL ----------
mesh_data = trimesh.load("Nike.glb")

# If GLB loads as scene → merge meshes
if isinstance(mesh_data, trimesh.Scene):
    mesh_data = trimesh.util.concatenate(tuple(mesh_data.geometry.values()))

# ---------- FIX SCALE + CENTER ----------
mesh_data.apply_translation(-mesh_data.centroid)   # center model

scale_factor = 4  # 🔺 increase if still small (try 0.1 or 0.2)
mesh_data.apply_scale(scale_factor)

mesh = pyrender.Mesh.from_trimesh(mesh_data)

# ---------- PYRENDER SETUP ----------
scene = pyrender.Scene()

mesh_node = scene.add(mesh)   # keep reference

camera = pyrender.IntrinsicsCamera(fx=800, fy=800, cx=320, cy=240)
cam_node = scene.add(camera)

light = pyrender.DirectionalLight(color=np.ones(3), intensity=3.0)
scene.add(light)

renderer = pyrender.OffscreenRenderer(640, 480)

# ---------- CAMERA ----------
cap = cv2.VideoCapture(0)

K = np.array([[800, 0, 320],
              [0, 800, 240],
              [0,   0,   1]], dtype=np.float32)

dist = np.zeros((4, 1))

# ---------- MAIN LOOP ----------
while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    kp2, des2 = orb.detectAndCompute(gray, None)

    if des2 is not None:
        matches = bf.match(des1, des2)
        matches = sorted(matches, key=lambda x: x.distance)[:50]

        if len(matches) > 10:

            src_pts = np.float32(
                [kp1[m.queryIdx].pt for m in matches]
            ).reshape(-1, 1, 2)

            dst_pts = np.float32(
                [kp2[m.trainIdx].pt for m in matches]
            ).reshape(-1, 1, 2)

            H, _ = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5)

            if H is not None:

                # ---- Decompose homography to pose ----
                _, Rs, Ts, _ = cv2.decomposeHomographyMat(H, K)

                R = Rs[0]
                t = Ts[0]

                pose = np.eye(4)
                pose[:3, :3] = R
                pose[:3, 3] = t.flatten()

                # 🔺 Move model slightly forward so it appears on image
                pose[2, 3] += 0.5

                # Update camera pose
                scene.set_pose(cam_node, pose)

                # Render 3D
                color, depth = renderer.render(scene)

                # Overlay on frame
                mask = depth > 0
                frame[mask] = color[mask]

    cv2.imshow("Python Image AR", frame)

    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()

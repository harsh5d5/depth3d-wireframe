import cv2
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

image_path = 'exampls/test_5.png'  
depth_image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)  
if depth_image is None:
    raise FileNotFoundError(f"Could not load image at '{image_path}'. Check if the file exists and the name is spelled correctly.")
Z = depth_image.astype(np.float32)
Z = Z / 255.0  
height, width = Z.shape
X, Y = np.meshgrid(np.arange(width), np.arange(height))

# Dynamically calculate downsample rate to keep the max dimension around 100 points
max_dim = max(height, width)
downsample_rate = max(1, max_dim // 100)
X = X[::downsample_rate, ::downsample_rate]
Y = Y[::downsample_rate, ::downsample_rate]
Z = Z[::downsample_rate, ::downsample_rate]

# Scale Z to make the 3D aspect ratio look proportional (Z goes 0-1, X/Y go 0-max_dim)
Z = Z * (max_dim * 0.4)

fig = plt.figure(figsize=(16, 8))


ax1 = fig.add_subplot(1, 2, 1)
ax1.imshow(depth_image)
ax1.set_title('Original Depth Image')
ax1.axis('off')  


ax2 = fig.add_subplot(1, 2, 2, projection='3d')


ax2.plot_wireframe(X, Y, Z, color='darkblue', linewidth=0.5)

ax2.set_title('3D Depth Wireframe Mesh')
ax2.set_xlabel('X-axis')
ax2.set_ylabel('Y-axis')
ax2.set_zlabel('Depth')

plt.tight_layout()
plt.show()
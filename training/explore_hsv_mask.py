import sys

import cv2
import numpy as np
import matplotlib.pyplot as plt


# Usage: python training/explore_hsv_mask.py path/to/lionfish_photo.jpg
path = sys.argv[1]
img = cv2.imread(path, cv2.IMREAD_COLOR)
window_name = "Lionfish"
#cv2.imwrite("images/new-but-same.jpg")
#rotated = cv2.rotate(img, 0)

#height, width = img.shape[:2]

#half = cv2.resize(img, None, fx = 0.5, fy = 0.5)
#bigger = cv2.resize(img, (8000, 8000))

#Titles = ["Original", "Half", "Bigger"]
#images = [img, half, bigger]


rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)

edges = cv2.Canny(rgb, 100, 200)

r, g, b = cv2.split(rgb)
h, s, v = cv2.split(hsv)

Titles2 = ["r", "g", "b", "h", "s", "v", "edges"]
images2 = [r, g, b, h, s, v, edges]

for i in range(len(Titles2)):
    plt.subplot(2, 7, i+1)
    plt.title(Titles2[i])
    if i < 3:
        plt.imshow(images2[i], cmap='grey')
    elif i == 6:
        plt.imshow(images2[i], cmap='bone')
    else:
        plt.imshow(images2[i])
#plt.show()

lower_red = np.array([0, 150, 100])
upper_red = np.array([15, 255, 255])
mask1 = cv2.inRange(hsv, lower_red, upper_red)

lower_orange = np.array([16, 120, 100])
upper_orange = np.array([26, 255, 255])
mask2 = cv2.inRange(hsv, lower_orange, upper_orange)

combined_mask = cv2.bitwise_or(mask1, mask2)

cv2.imshow("Testing", combined_mask)
cv2.waitKey(0)
cv2.destroyAllWindows()

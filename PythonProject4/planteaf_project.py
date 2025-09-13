import cv2

import numpy as np
img=cv2.imread("img.png")
resize=cv2.resize(img,(600,400))
hsv=cv2.cvtColor(resize,cv2.COLOR_BGR2HSV)

#SET BOUNDARIES
lower=np.array([10,50,50])
upper=np.array([35,255,255])
mask=cv2.inRange(hsv,lower,upper)
disease_area=cv2.bitwise_and(resize,resize,mask=mask)
contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
output=resize.copy()
cv2.drawContours(output,contours,-1,(0,255,0),2)
cv2.imshow("img",img)
cv2.imshow("mask",mask)
cv2.imshow("disease_area",disease_area)
cv2.imshow("output",output)
cv2.waitKey(0)

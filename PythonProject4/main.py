import cv2

img=cv2.imread("SUHANI.jpg")
cv2.imshow("image",img)
gray=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
cv2.imshow("Gray Image",gray)
hsv=cv2.cvtColor(img,cv2.COLOR_BGR2HSV)
cv2.imshow("HSV Image",hsv)
_, bw=cv2.threshold(gray,127,255,cv2.THRESH_BINARY)
cv2.imshow("BW Image",bw)
resize=cv2.resize(img,(600,400))
cv2.imshow("Resize Image",resize)
cv2.waitKey(0)


import cv2

img = cv2.imread("SUHANI.jpg")
cv2.imshow("img",img)
gray=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
face_cascade=cv2.CascadeClassifier("haarcascade_frontalface_default.xml")
faces=face_cascade.detectMultiScale(gray,1.1,5)


for(x,y,w,h) in faces:
    cv2.rectangle(img,(x,y),(x+w,y+h),(0,0,255),5)

    resized = cv2.resize(img[y:y + h, x:x + w], (100, 100))

cv2.imshow("face",img)

cv2.waitKey(0)
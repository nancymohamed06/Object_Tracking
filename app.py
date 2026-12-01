import cv2
import numpy as np
import matplotlib.pyplot as plt
import streamlit as st
import tempfile

def convert_to_rgb(image):
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


st.title('Object Tracking Project..')
video_file = st.file_uploader('Upload a video' , type=['mp4','avi','mov'] , key='video_uploader')

if video_file is not None:
    tfile = tempfile.NamedTemporaryFile(delete=False)
    tfile.write(video_file.read())
    tfile.close()

    col1,col2=st.columns(2)
    with col1:
        st.header('Masked Video')
        stframe1 = st.empty()
    with col2:
        st.header('Tracked Video')
        stframe2 = st.empty()

    background_subtract = cv2.createBackgroundSubtractorMOG2()
    captures = cv2.VideoCapture(tfile.name)

    while captures.isOpened():
        ret, frame = captures.read()
        if not ret:
            break
        fg_mask = background_subtract.apply(frame)
        (countours ,_) = cv2.findContours(fg_mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        for co in countours:
            if cv2.contourArea(co) > 500:
                x,y,w,h = cv2.boundingRect(co)
                cv2.rectangle(frame,(x,y),(x+w,y+h),(0,255,0),2)

        stframe1.image(fg_mask, caption='Foreground Mask')
        stframe2.image(frame, caption='Tracked Objects')
    captures.release()
  





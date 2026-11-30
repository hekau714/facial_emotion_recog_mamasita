# facial_emotion_recog_mamasita
mamasita despasita quepasa la pasita

uses samithsachidanandan's human-face emotions dataset with 5 classes: angry, sad, happy, surprised (misspelled suprised in the labels) and fear
has dohuya 46x46 black and white png images of human faces
raw dataset available through download_raw.py. it has weird photos in it, that are not png, not black and white, and not 48x48
extracting landmarks through MediaPipe by running upscale_borderize.py (to make extraction easier) and then extract_face_landmarks.py deals with the problem by ignoring those files, but take it into account when doing something with it.
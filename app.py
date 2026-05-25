import streamlit as st
import cv2
import numpy as np
from ultralytics import YOLO
from PIL import Image
import os

# =========================================
# CREATE OUTPUT FOLDER
# =========================================

os.makedirs("outputs", exist_ok=True)

# =========================================
# PAGE TITLE
# =========================================

st.title("AI Face and Body Detection App")

# =========================================
# LOAD YOLO MODEL
# =========================================

model = YOLO("yolov8n.pt")

# =========================================
# IMAGE UPLOAD
# =========================================

uploaded_file = st.file_uploader(
    "Upload Image",
    type=["jpg", "jpeg", "png"]
)

# =========================================
# FEATURE SELECTION
# =========================================

option = st.selectbox(
    "Choose Feature",
    (
        "Face Detection",
        "Body Detection",
        "Face + Body Detection",
        "Resize Image"
    )
)

# =========================================
# PROCESS IMAGE
# =========================================

if uploaded_file is not None:

    # Read image
    image = Image.open(uploaded_file)

    # Convert to numpy array
    image = np.array(image)

    # Convert RGB to BGR
    image = cv2.cvtColor(
        image,
        cv2.COLOR_RGB2BGR
    )

    # Copy image
    output = image.copy()

    # =====================================
    # FACE DETECTION
    # =====================================

    if option == "Face Detection":

        face_detector = cv2.CascadeClassifier(
            cv2.data.haarcascades +
            "haarcascade_frontalface_default.xml"
        )

        gray = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY
        )

        faces = face_detector.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=8,
            minSize=(80, 80)
        )

        face_count = 0

        for (x, y, w, h) in faces:

            face_count += 1

            # Draw rectangle
            cv2.rectangle(
                output,
                (x, y),
                (x+w, y+h),
                (0,255,0),
                3
            )

            # Face label
            cv2.putText(
                output,
                f"Face {face_count}",
                (x, y-10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0,255,0),
                2
            )

            # Crop face
            face_crop = image[
                y:y+h,
                x:x+w
            ]

            # Save face
            cv2.imwrite(
                f"outputs/face_{face_count}.jpg",
                face_crop
            )

        st.write(
            f"Faces Detected: {face_count}"
        )

    # =====================================
    # BODY DETECTION
    # =====================================

    elif option == "Body Detection":

        results = model(image)

        person_count = 0

        for result in results:

            boxes = result.boxes

            for box in boxes:

                cls = int(box.cls[0])

                # PERSON CLASS = 0
                if cls == 0:

                    person_count += 1

                    x1, y1, x2, y2 = map(
                        int,
                        box.xyxy[0]
                    )

                    # Draw rectangle
                    cv2.rectangle(
                        output,
                        (x1, y1),
                        (x2, y2),
                        (255,0,0),
                        3
                    )

                    # Person label
                    cv2.putText(
                        output,
                        f"Person {person_count}",
                        (x1, y1-10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (255,0,0),
                        2
                    )

                    # Crop body
                    body_crop = image[
                        y1:y2,
                        x1:x2
                    ]

                    # Save body
                    cv2.imwrite(
                        f"outputs/body_{person_count}.jpg",
                        body_crop
                    )

        st.write(
            f"Persons Detected: {person_count}"
        )

    # =====================================
    # FACE + BODY DETECTION
    # =====================================

    elif option == "Face + Body Detection":

        # FACE DETECTOR
        face_detector = cv2.CascadeClassifier(
            cv2.data.haarcascades +
            "haarcascade_frontalface_default.xml"
        )

        gray = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY
        )

        faces = face_detector.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=8,
            minSize=(80, 80)
        )

        face_count = 0

        for (x, y, w, h) in faces:

            face_count += 1

            # Draw face box
            cv2.rectangle(
                output,
                (x, y),
                (x+w, y+h),
                (0,255,0),
                3
            )

            # Face label
            cv2.putText(
                output,
                f"Face {face_count}",
                (x, y-10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0,255,0),
                2
            )

            # Save face
            face_crop = image[
                y:y+h,
                x:x+w
            ]

            cv2.imwrite(
                f"outputs/face_{face_count}.jpg",
                face_crop
            )

        # BODY DETECTION
        results = model(image)

        person_count = 0

        for result in results:

            boxes = result.boxes

            for box in boxes:

                cls = int(box.cls[0])

                if cls == 0:

                    person_count += 1

                    x1, y1, x2, y2 = map(
                        int,
                        box.xyxy[0]
                    )

                    # Draw body box
                    cv2.rectangle(
                        output,
                        (x1, y1),
                        (x2, y2),
                        (255,0,0),
                        3
                    )

                    # Person label
                    cv2.putText(
                        output,
                        f"Person {person_count}",
                        (x1, y1-10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (255,0,0),
                        2
                    )

                    # Save body
                    body_crop = image[
                        y1:y2,
                        x1:x2
                    ]

                    cv2.imwrite(
                        f"outputs/body_{person_count}.jpg",
                        body_crop
                    )

        st.write(
            f"Faces Detected: {face_count}"
        )

        st.write(
            f"Persons Detected: {person_count}"
        )

    # =====================================
    # RESIZE IMAGE
    # =====================================

    elif option == "Resize Image":

        st.subheader("Enter Resize Dimensions")

        resize_width = st.number_input(
            "Enter Width",
            min_value=1,
            value=300
        )

        resize_height = st.number_input(
            "Enter Height",
            min_value=1,
            value=300
        )

        if st.button("Resize Image"):

            resized = cv2.resize(
                image,
                (resize_width, resize_height)
            )

            output = resized

            st.write(
                f"Resized Image Size: {resize_width} x {resize_height}"
            )

    # =====================================
    # SHOW OUTPUT IMAGE
    # =====================================

    output = cv2.cvtColor(
        output,
        cv2.COLOR_BGR2RGB
    )

    st.image(
        output,
        caption="Output Image",
        use_container_width=True
    )
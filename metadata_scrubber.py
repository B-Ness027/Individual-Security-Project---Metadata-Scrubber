'''
Created on Sep 15, 2026

@author: whatw
'''

import cv2
import piexif
from PIL import Image
from ultralytics import YOLO
import os
import sys

#function to call to verify file path is legitimate
def take_in_image(image_path):
    try:
        image = Image.open(image_path)
        exif_dict = piexif.load(image.info.get("exif", b""))
        return image, exif_dict
    except FileNotFoundError:
        print("File not found.")
        return

#function to call to display valid metadata fields to user
def metadata_stats(exif_dict):
    print("\nMetadata fields:")
    for field_name in exif_dict:
        if exif_dict[field_name]:
            print(f"\n[{field_name}]")
            for tag, value in exif_dict[field_name].items():
                tag_name = piexif.TAGS[field_name][tag]["name"]
                print(f"  {tag_name}: {value}")
                
#function to call to remove user-defined fields
def scrub_metadata(exif_dict, fields_to_delete):
    for field_name in exif_dict:
        if exif_dict[field_name]:
            to_delete = []
            for tag, value in exif_dict[field_name].items():
                tag_name = piexif.TAGS[field_name][tag]["name"]
                if tag_name in fields_to_delete:
                    to_delete.append(tag)
            for tag in to_delete:
                del exif_dict[field_name][tag]
    return exif_dict

#function to call to pixelate faces
def pixelate_faces(scrubbed_image, method = "pixelate"):
    try:
        img = cv2.imread(scrubbed_image)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        face_cascade = cv2.CascadeClassifier(r"C:\Users\whatw\Downloads\haarcascade_frontalface_default.xml")
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)

        if len(faces) == 0:
            print("No faces detected.")
            return
        
        for (x, y, w, h) in faces:
            roi = img[y:y+h, x:x+w]
            if method == "pixelate":
                roi = cv2.resize(roi, (w//20, h//20)) #can play with these values to alter pixel size
                roi = cv2.resize(roi, (w, h), interpolation=cv2.INTER_NEAREST)
            img[y:y+h, x:x+w] = roi
        face_output_path = os.path.splitext(scrubbed_image)[0] + "&censored.jpg"
        cv2.imwrite(face_output_path, img)
        print(f"\nFaces censored and saved to: {face_output_path}")
            
    except Exception:
        print("\nError censoring faces.")
        
    #return path so it can be passed into other functions (if necessary)
    return face_output_path
        
#function to call to pixelate license plates   
def pixelate_license_plates(scrubbed_image, method):
    try:
        
        license_plate_model = r"C:\Users\whatw\Downloads\license_plate_detector.pt"
        model = YOLO(license_plate_model)
        
        img = cv2.imread(scrubbed_image)
        results = model.predict(source = img, conf = 0.5)
        
        detected = False
        
        for r in results:
            for box in r.boxes:
                if method == "pixelate":
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    detected = True
                    roi = img[y1:y2, x1:x2]
                    pixel_size = 20 #can play with this value to alter pixel size
                    temp = cv2.resize(roi, (pixel_size, pixel_size), interpolation=cv2.INTER_LINEAR)
                    pixelated = cv2.resize(temp, (roi.shape[1], roi.shape[0]), interpolation=cv2.INTER_NEAREST)
                    img[y1:y2, x1:x2] = pixelated
                    
        license_plate_output_path = os.path.splitext(scrubbed_image)[0] + "&censored.jpg"
        cv2.imwrite(license_plate_output_path, img)
        
        if not detected:
            print("\nNo license plates detected.")
            return
        else:
            print(f"\nLicense plates censored and saved to: {license_plate_output_path}")
        
    except Exception:
        print("\nError censoring license plates.")
        
def main():
    
    image_path = input("Enter the path to your image file: \n").strip()

    if not os.path.isfile(image_path):
        print("File not found.")
        return
    
    image, exif_dict = take_in_image(image_path)
    
    #second function call
    metadata_stats(exif_dict)
    
    user_input_fields = input("\nEnter fields you wish to scrub (comma-separated).\n").strip()
    fields_to_delete = [f.strip() for f in user_input_fields.split(",") if f.strip()]
    
    #third function call
    updated_exif = scrub_metadata(exif_dict, fields_to_delete)
    
    file_output_path = os.path.splitext(image_path)[0] + "_scrubbed.jpg"

    try:
        exif_bytes = piexif.dump(updated_exif)
        image.save(file_output_path, "jpeg", exif=exif_bytes)
        print(f"Updated image saved here: {file_output_path}")
        scrubbed_image = file_output_path
    except Exception:
        print(f"Unable to save updated image.")

    choice = input("\nWould you like to censor faces or license plates? (yes/no): \n").strip().lower()
    
    if choice == "yes":
        
        choice2 = input("\nWhich one? (faces/license plates): \n").strip().lower()
        
        if choice2 == "faces":
            method = "pixelate"
            #fourth function call
            pixelate_faces(scrubbed_image, method)
            sys.exit(0)
        
        if choice2 == "license plates":
            method = "pixelate"
            #alternate fourth method call
            pixelate_license_plates(scrubbed_image, method)
            sys.exit(0)
    
    if choice == "no":
        sys.exit(0)
    
if __name__ == "__main__":
    main()
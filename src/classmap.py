"""Class matching between PlantVillage (lab) and PlantDoc (field).

Each entry: unified class name -> (PlantVillage folder, PlantDoc folder).
Only classes that exist in BOTH datasets are kept, so every model is trained
and evaluated on exactly the same label set.

Dropped on purpose:
  * "Tomato two spotted spider mites leaf" - only 2 field images in PlantDoc
    train and 0 in test, too few to evaluate.
  * PlantVillage classes with no PlantDoc counterpart (e.g. Orange
    Haunglongbing, Grape Esca, Tomato Target Spot, Peach Bacterial spot).
"""

CLASS_MAP = {
    "apple_scab":               ("Apple___Apple_scab",                                   "Apple Scab Leaf"),
    "apple_healthy":            ("Apple___healthy",                                      "Apple leaf"),
    "apple_cedar_rust":         ("Apple___Cedar_apple_rust",                             "Apple rust leaf"),
    "pepper_healthy":           ("Pepper,_bell___healthy",                               "Bell_pepper leaf"),
    "pepper_bacterial_spot":    ("Pepper,_bell___Bacterial_spot",                        "Bell_pepper leaf spot"),
    "blueberry_healthy":        ("Blueberry___healthy",                                  "Blueberry leaf"),
    "cherry_healthy":           ("Cherry_(including_sour)___healthy",                    "Cherry leaf"),
    "corn_gray_leaf_spot":      ("Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",   "Corn Gray leaf spot"),
    "corn_northern_leaf_blight":("Corn_(maize)___Northern_Leaf_Blight",                  "Corn leaf blight"),
    "corn_common_rust":         ("Corn_(maize)___Common_rust_",                          "Corn rust leaf"),
    "peach_healthy":            ("Peach___healthy",                                      "Peach leaf"),
    "potato_early_blight":      ("Potato___Early_blight",                                "Potato leaf early blight"),
    "potato_late_blight":       ("Potato___Late_blight",                                 "Potato leaf late blight"),
    "raspberry_healthy":        ("Raspberry___healthy",                                  "Raspberry leaf"),
    "soybean_healthy":          ("Soybean___healthy",                                    "Soyabean leaf"),
    "squash_powdery_mildew":    ("Squash___Powdery_mildew",                              "Squash Powdery mildew leaf"),
    "strawberry_healthy":       ("Strawberry___healthy",                                 "Strawberry leaf"),
    "tomato_early_blight":      ("Tomato___Early_blight",                                "Tomato Early blight leaf"),
    "tomato_septoria":          ("Tomato___Septoria_leaf_spot",                          "Tomato Septoria leaf spot"),
    "tomato_healthy":           ("Tomato___healthy",                                     "Tomato leaf"),
    "tomato_bacterial_spot":    ("Tomato___Bacterial_spot",                              "Tomato leaf bacterial spot"),
    "tomato_late_blight":       ("Tomato___Late_blight",                                 "Tomato leaf late blight"),
    "tomato_mosaic_virus":      ("Tomato___Tomato_mosaic_virus",                         "Tomato leaf mosaic virus"),
    "tomato_yellow_curl_virus": ("Tomato___Tomato_Yellow_Leaf_Curl_Virus",               "Tomato leaf yellow virus"),
    "tomato_leaf_mold":         ("Tomato___Leaf_Mold",                                   "Tomato mold leaf"),
    "grape_healthy":            ("Grape___healthy",                                      "grape leaf"),
    "grape_black_rot":          ("Grape___Black_rot",                                    "grape leaf black rot"),
}

CLASSES = sorted(CLASS_MAP)                    # fixed order -> label index
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
NUM_CLASSES = len(CLASSES)

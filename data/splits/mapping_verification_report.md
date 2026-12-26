# Class Mapping Verification Report

- **Verified Common Classes**: 27
- **Excluded PlantVillage Classes**: 11
- **Excluded PlantDoc Classes**: 1

## Mapped Classes (Identical Index Across Domains)

| Index | Canonical Class | PlantVillage Folder | PlantDoc Folder |
|---:|---|---|---|
| 0 | `Apple___Apple_scab` | `Apple___Apple_scab` | `Apple_Scab_Leaf` |
| 1 | `Apple___Cedar_apple_rust` | `Apple___Cedar_apple_rust` | `Apple_rust_leaf` |
| 2 | `Apple___healthy` | `Apple___healthy` | `Apple_leaf` |
| 3 | `Bell_pepper___Bacterial_spot` | `Pepper,_bell___Bacterial_spot` | `Bell_pepper_leaf_spot` |
| 4 | `Bell_pepper___healthy` | `Pepper,_bell___healthy` | `Bell_pepper_leaf` |
| 5 | `Blueberry___healthy` | `Blueberry___healthy` | `Blueberry_leaf` |
| 6 | `Cherry___healthy` | `Cherry_(including_sour)___healthy` | `Cherry_leaf` |
| 7 | `Corn___Common_rust` | `Corn_(maize)___Common_rust_` | `Corn_rust_leaf` |
| 8 | `Corn___Gray_leaf_spot` | `Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot` | `Corn_Gray_leaf_spot` |
| 9 | `Corn___Northern_Leaf_Blight` | `Corn_(maize)___Northern_Leaf_Blight` | `Corn_leaf_blight` |
| 10 | `Grape___Black_rot` | `Grape___Black_rot` | `grape_leaf_black_rot` |
| 11 | `Grape___healthy` | `Grape___healthy` | `grape_leaf` |
| 12 | `Peach___healthy` | `Peach___healthy` | `Peach_leaf` |
| 13 | `Potato___Early_blight` | `Potato___Early_blight` | `Potato_leaf_early_blight` |
| 14 | `Potato___Late_blight` | `Potato___Late_blight` | `Potato_leaf_late_blight` |
| 15 | `Raspberry___healthy` | `Raspberry___healthy` | `Raspberry_leaf` |
| 16 | `Soybean___healthy` | `Soybean___healthy` | `Soyabean_leaf` |
| 17 | `Squash___Powdery_mildew` | `Squash___Powdery_mildew` | `Squash_Powdery_mildew_leaf` |
| 18 | `Strawberry___healthy` | `Strawberry___healthy` | `Strawberry_leaf` |
| 19 | `Tomato___Bacterial_spot` | `Tomato___Bacterial_spot` | `Tomato_leaf_bacterial_spot` |
| 20 | `Tomato___Early_blight` | `Tomato___Early_blight` | `Tomato_Early_blight_leaf` |
| 21 | `Tomato___Late_blight` | `Tomato___Late_blight` | `Tomato_leaf_late_blight` |
| 22 | `Tomato___Leaf_Mold` | `Tomato___Leaf_Mold` | `Tomato_mold_leaf` |
| 23 | `Tomato___Septoria_leaf_spot` | `Tomato___Septoria_leaf_spot` | `Tomato_Septoria_leaf_spot` |
| 24 | `Tomato___Tomato_Yellow_Leaf_Curl_Virus` | `Tomato___Tomato_Yellow_Leaf_Curl_Virus` | `Tomato_leaf_yellow_virus` |
| 25 | `Tomato___Tomato_mosaic_virus` | `Tomato___Tomato_mosaic_virus` | `Tomato_leaf_mosaic_virus` |
| 26 | `Tomato___healthy` | `Tomato___healthy` | `Tomato_leaf` |

## Excluded Classes

- **PlantVillage** `Apple___Black_rot`: No corresponding class in PlantDoc.
- **PlantVillage** `Cherry_(including_sour)___Powdery_mildew`: No corresponding class in PlantDoc.
- **PlantVillage** `Corn_(maize)___healthy`: No healthy corn leaf class in PlantDoc.
- **PlantVillage** `Grape___Esca_(Black_Measles)`: No corresponding class in PlantDoc.
- **PlantVillage** `Grape___Leaf_blight_(Isariopsis_Leaf_Spot)`: No corresponding class in PlantDoc.
- **PlantVillage** `Orange___Haunglongbing_(Citrus_greening)`: No citrus/orange class in PlantDoc.
- **PlantVillage** `Peach___Bacterial_spot`: No corresponding class in PlantDoc.
- **PlantVillage** `Potato___healthy`: No healthy potato leaf class in PlantDoc.
- **PlantVillage** `Strawberry___Leaf_scorch`: No corresponding class in PlantDoc.
- **PlantVillage** `Tomato___Spider_mites Two-spotted_spider_mite`: PlantDoc has only 2 images (0 in test), insufficient for stratified calibration & OOD evaluation.
- **PlantVillage** `Tomato___Target_Spot`: No corresponding class in PlantDoc.
- **PlantDoc** `Tomato_two_spotted_spider_mites_leaf`: Only 2 samples in train and 0 in test; insufficient for calibration/test split.
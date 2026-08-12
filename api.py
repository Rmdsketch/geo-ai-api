from fastapi import FastAPI, UploadFile, File, HTTPException
import shutil
import os
from modules.pipeline import process_tif_to_shapefile

app = FastAPI(title="GeoAI Tiling & Detection API", version="1.0")

UPLOAD_DIR = "input_tif"
OUTPUT_DIR = "output"

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

@app.post("/predict/")
async def predict_tif(file: UploadFile = File(...)):
    # 1. Simpan file TIF yang di-upload ke folder input_tif
    file_path = os.path.join(UPLOAD_DIR, file.filename)
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
        
    output_shp = os.path.join(OUTPUT_DIR, f"{os.path.splitext(file.filename)[0]}.shp")
    
    try:
        # 2. Jalankan pipeline yang sudah Anda buat
        process_tif_to_shapefile(
            input_folder=UPLOAD_DIR,
            model_path="model_dir/palmCounting-model.onnx",
            yaml_path="model_dir/data.yaml",
            output_shp_path=output_shp,
            tile_width=640,
            tile_height=640,
            min_distance=3.0,
            conf_threshold=0.3,
            nms_threshold=0.3
        )
        return {
            "status": "success",
            "message": "Deteksi berhasil dilakukan!",
            "output_shapefile": output_shp
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))